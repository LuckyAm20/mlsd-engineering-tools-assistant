import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';

const host = process.env.WEB_HOST ?? '0.0.0.0';
const port = Number(process.env.WEB_PORT ?? 3000);
const api = new URL(process.env.API_URL ?? 'http://127.0.0.1:8000');

if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('WEB_PORT must be an integer from 1 to 65535');
}
if (!['http:', 'https:'].includes(api.protocol) || api.href !== `${api.origin}/`) {
  throw new Error('API_URL must be an HTTP(S) origin without credentials or a path');
}

const requestLimit = 8 * 1024;
const upstreamLimit = 512 * 1024;
const requestDeadlineMs = 3_000;
const upstreamDeadlineMs = 5_000;
const securityHeaders = {
  'Cache-Control': 'no-store',
  'Content-Security-Policy': [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "connect-src 'self'",
    "form-action 'self'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
  ].join('; '),
  'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
};

const assets = new Map(
  await Promise.all(
    [
      ['/', 'index.html', 'text/html; charset=utf-8'],
      ['/app.js', 'app.js', 'text/javascript; charset=utf-8'],
      ['/styles.css', 'styles.css', 'text/css; charset=utf-8'],
    ].map(async ([route, file, type]) => [
      route,
      { type, body: await readFile(new URL(file, import.meta.url)) },
    ]),
  ),
);
const upstreamRoutes = new Map([
  ['/api/v1/search', 'POST'],
  ['/api/v1/catalog', 'GET'],
  ['/healthz', 'GET'],
  ['/readyz', 'GET'],
  ['/openapi.json', 'GET'],
]);

class GatewayError extends Error {
  constructor(status, code, message, headers = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.headers = headers;
  }
}

function send(response, status, type, body, headers = {}, head = false) {
  if (response.destroyed) return;
  response.writeHead(status, {
    ...securityHeaders,
    ...headers,
    'Content-Type': type,
    'Content-Length': Buffer.byteLength(body),
  });
  response.end(head ? undefined : body);
}

function fail(response, error) {
  send(
    response,
    error.status,
    'application/json; charset=utf-8',
    JSON.stringify({ error: { code: error.code, message: error.message } }),
    error.headers,
  );
}

function isJson(contentType) {
  return contentType?.split(';', 1)[0].trim().toLowerCase() === 'application/json';
}

function readRequest(request) {
  const tooLarge = new GatewayError(413, 'payload_too_large', 'Request exceeds 8 KiB', {
    Connection: 'close',
  });
  if (Number(request.headers['content-length']) > requestLimit) {
    request.resume();
    throw tooLarge;
  }

  return new Promise((resolve, reject) => {
    let length = 0;
    const chunks = [];
    const timer = setTimeout(() => {
      stop(
        new GatewayError(408, 'request_timeout', 'Request body deadline exceeded', {
          Connection: 'close',
        }),
      );
    }, requestDeadlineMs);
    timer.unref();

    function stop(error) {
      clearTimeout(timer);
      request.off('data', onData);
      request.off('end', stop);
      request.off('error', stop);
      request.off('close', onClose);
      if (error) {
        request.resume();
        reject(error);
      } else {
        resolve(Buffer.concat(chunks, length));
      }
    }

    function onData(chunk) {
      length += chunk.byteLength;
      if (length > requestLimit) stop(tooLarge);
      else chunks.push(chunk);
    }

    function onClose() {
      stop(new GatewayError(400, 'invalid_request', 'Request body was interrupted'));
    }

    request.on('data', onData);
    request.once('end', stop);
    request.once('error', stop);
    request.once('close', onClose);
  });
}

async function readUpstream(upstream) {
  const chunks = [];
  let length = 0;
  if (!isJson(upstream.headers.get('content-type')) || !upstream.body) {
    throw new Error('The upstream response must be JSON');
  }
  for await (const chunk of upstream.body) {
    length += chunk.byteLength;
    if (length > upstreamLimit) throw new Error('The upstream response exceeded its limit');
    chunks.push(chunk);
  }
  const result = Buffer.concat(chunks, length);
  JSON.parse(result.toString('utf8'));
  return result;
}

async function proxy(path, method, request, response) {
  let body;
  if (method === 'POST') {
    if (['same-site', 'cross-site'].includes(request.headers['sec-fetch-site'])) {
      throw new GatewayError(403, 'cross_origin', 'Send search requests from the web app origin');
    }
    if (!isJson(request.headers['content-type'])) {
      throw new GatewayError(415, 'unsupported_media_type', 'Use application/json');
    }
    body = await readRequest(request);
  }

  if (response.destroyed) return;
  const deadline = AbortSignal.timeout(upstreamDeadlineMs);
  const client = new AbortController();
  const onClose = () => client.abort();
  response.once('close', onClose);
  try {
    const upstream = await fetch(new URL(path, api), {
      method,
      headers: body
        ? { Accept: 'application/json', 'Content-Type': 'application/json' }
        : { Accept: 'application/json' },
      body,
      redirect: 'error',
      signal: AbortSignal.any([deadline, client.signal]),
    });
    const result = await readUpstream(upstream);
    const headers = {};
    for (const name of ['X-Request-ID', 'Retry-After']) {
      const value = upstream.headers.get(name);
      if (value) headers[name] = value;
    }
    send(response, upstream.status, 'application/json; charset=utf-8', result, headers);
  } catch {
    if (client.signal.aborted) return;
    if (deadline.aborted) {
      throw new GatewayError(504, 'upstream_timeout', 'Search API deadline exceeded');
    }
    throw new GatewayError(502, 'upstream_unavailable', 'Search API is unavailable');
  } finally {
    response.off('close', onClose);
    client.abort();
  }
}

const server = createServer({
  headersTimeout: 5_000,
  requestTimeout: 10_000,
  connectionsCheckingInterval: 1_000,
}, async (request, response) => {
  try {
    const path = request.url.split('?', 1)[0];
    const asset = assets.get(path);
    const upstreamMethod = upstreamRoutes.get(path);
    if (asset && ['GET', 'HEAD'].includes(request.method)) {
      send(response, 200, asset.type, asset.body, {}, request.method === 'HEAD');
    } else if (upstreamMethod === request.method) {
      await proxy(path, upstreamMethod, request, response);
    } else if (asset || upstreamMethod) {
      throw new GatewayError(405, 'method_not_allowed', 'Method not allowed', {
        Allow: upstreamMethod ?? 'GET, HEAD',
      });
    } else {
      throw new GatewayError(404, 'not_found', 'Route not found');
    }
  } catch (error) {
    request.resume();
    fail(
      response,
      error instanceof GatewayError
        ? error
        : new GatewayError(500, 'internal_error', 'Web gateway error'),
    );
  }
});

server.listen(port, host, () => {
  console.log(`Engineering Tools Discovery Assistant listening on ${host}:${port}`);
});

function stop() {
  server.close((error) => {
    if (error) process.exitCode = 1;
  });
}

process.once('SIGINT', stop);
process.once('SIGTERM', stop);
