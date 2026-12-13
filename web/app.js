const maxQueryChars = 1000;
const browserDeadlineMs = 6_000;
const form = document.getElementById('search-form');
const queryField = document.getElementById('query');
const queryLength = document.getElementById('query-length');
const submitButton = document.getElementById('submit-query');
const searchStatus = document.getElementById('search-status');
const results = document.getElementById('results');
const recommendations = document.getElementById('recommendations');
const catalogStatus = document.getElementById('catalog-status');
const retryReadiness = document.getElementById('retry-readiness');
const catalogView = document.getElementById('catalog-view');
const catalogTools = document.getElementById('catalog-tools');
const catalogFeedback = document.getElementById('catalog-feedback');
const retryCatalog = document.getElementById('retry-catalog');
const categories = new Map([
  ['storage', 'Хранилища'],
  ['network', 'Сеть'],
  ['debugging', 'Отладка'],
  ['performance', 'Производительность'],
  ['monitoring', 'Мониторинг'],
  ['http', 'HTTP'],
  ['platform', 'Платформа'],
]);

let readinessPending = false;
let catalogPending = false;
let catalogLoaded = false;

class ResponseError extends Error {
  constructor(status, code) {
    super(code);
    this.status = status;
    this.code = code;
  }
}

async function getJson(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    mode: 'same-origin',
    cache: 'no-store',
    signal: AbortSignal.timeout(browserDeadlineMs),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new ResponseError(response.status, data?.error?.code ?? data?.detail?.code);
  }
  return data;
}

function status(node, message, state = '') {
  node.dataset.state = state;
  node.textContent = message;
}

function element(tag, value = '', className = '') {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}

function documentationLink(value, label) {
  if (typeof value !== 'string') return null;
  try {
    const url = new URL(value);
    if (url.protocol !== 'https:' || url.username || url.password) return null;
    const link = element('a', 'Документация ->');
    link.href = url.href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.setAttribute('aria-label', `Документация ${label} (новая вкладка)`);
    return link;
  } catch {
    return null;
  }
}

async function checkReadiness() {
  if (readinessPending) return;
  readinessPending = true;
  retryReadiness.disabled = true;
  status(catalogStatus, 'Проверяем каталог…');
  try {
    const data = await getJson('/readyz');
    if (data?.status !== 'ready' || !Number.isInteger(data.catalog_size) || data.catalog_size < 1) {
      throw new Error('Invalid readiness response');
    }
    status(catalogStatus, `${data.catalog_size} утилит в каталоге`, 'ready');
    if (typeof data.catalog_version === 'string') catalogStatus.title = data.catalog_version;
    retryReadiness.hidden = true;
  } catch {
    status(catalogStatus, 'Каталог недоступен', 'offline');
    catalogStatus.removeAttribute('title');
    retryReadiness.hidden = false;
  } finally {
    readinessPending = false;
    retryReadiness.disabled = false;
  }
}

function renderSource(source, toolName, sourceUrl) {
  const block = element('div', '', 'source');
  const reference = element('div', '', 'source-reference');
  const start = source.line_start;
  const end = source.line_end;
  if (Number.isInteger(start) && Number.isInteger(end) && start > 0 && end >= start) {
    const lines = start === end ? `Строка ${start}` : `Строки ${start}-${end}`;
    reference.append(element('span', lines));
  }

  const link = documentationLink(source.source_url ?? sourceUrl, toolName);
  if (link) reference.append(link);
  if (reference.childElementCount) block.append(reference);

  if (typeof source.text === 'string' && source.text.trim()) {
    const excerpt = element('details', '', 'source-excerpt');
    excerpt.append(
      element('summary', 'Фрагмент документации'),
      element('blockquote', source.text),
    );
    block.append(excerpt);
  }
  return block;
}

function renderResults(data) {
  if (data?.status === 'no_answer') {
    status(
      searchStatus,
      'В каталоге не нашлось достаточно подтверждений для рекомендации. Уточните задачу или условия работы.',
      'notice',
    );
    return;
  }
  if (data?.status !== 'ok' || !Array.isArray(data.recommendations) || !data.recommendations.length || !Array.isArray(data.sources)) {
    throw new Error('Invalid search response');
  }

  const sources = new Map(data.sources.map((source) => [source?.source_id, source]));
  const cards = document.createDocumentFragment();
  for (const recommendation of data.recommendations) {
    const {
      name,
      tool_id: toolId,
      description_ru: description,
      source_ids: sourceIds,
      source_url: sourceUrl,
    } = recommendation;
    if (typeof name !== 'string' || typeof toolId !== 'string' || !Array.isArray(sourceIds)) {
      throw new Error('Invalid recommendation');
    }

    const citations = sourceIds.map((id) => sources.get(id)).filter((source) => source?.tool_id === toolId);
    const card = element('article', '', 'recommendation');
    card.append(element('h3', name));
    if (typeof description === 'string' && description.trim()) {
      card.append(element('p', description.trim(), 'recommendation-description'));
    }
    for (const source of citations) card.append(renderSource(source, name, sourceUrl));
    if (!citations.length) {
      const link = documentationLink(sourceUrl, name);
      if (link) {
        const reference = element('div', '', 'source source-reference');
        reference.append(link);
        card.append(reference);
      }
    }
    cards.append(card);
  }

  recommendations.replaceChildren(cards);
  results.hidden = false;
  status(searchStatus, 'Поиск завершён.', 'sr-only');
}

function validateQuery() {
  const text = queryField.value.trim();
  const length = Array.from(text).length;
  const tooLong = length > maxQueryChars;
  queryLength.textContent = `${length} / ${maxQueryChars}`;
  queryLength.dataset.invalid = String(tooLong);
  queryField.setCustomValidity(
    tooLong ? 'Сократите запрос до 1000 символов.' : text ? '' : 'Опишите задачу.',
  );
  return text;
}

function searchErrorMessage(error) {
  if (error?.name === 'TimeoutError' || [408, 504].includes(error?.status)) {
    return 'Сервис поиска не успел ответить. Повторите запрос.';
  }
  if ([502, 503].includes(error?.status) || error?.name === 'TypeError') {
    return 'Сервис поиска сейчас недоступен. Повторите запрос позже.';
  }
  if (error?.status === 429) return 'Слишком много запросов. Повторите поиск позже.';
  if (error?.status === 413) return 'Сократите запрос и повторите поиск.';
  if ([400, 422].includes(error?.status)) return 'Проверьте текст запроса и повторите поиск.';
  return 'Не удалось получить результаты. Повторите запрос позже.';
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = validateQuery();
  if (submitButton.disabled || !form.reportValidity()) return;

  submitButton.disabled = true;
  submitButton.textContent = 'Ищем…';
  results.hidden = true;
  recommendations.replaceChildren();
  status(searchStatus, 'Ищем утилиты в каталоге…', 'sr-only');
  try {
    const data = await getJson('/api/v1/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    if (queryField.value.trim() === query) renderResults(data);
    else status(searchStatus, '');
    if (catalogStatus.dataset.state === 'offline') void checkReadiness();
  } catch (error) {
    status(searchStatus, searchErrorMessage(error), 'error');
    if ([502, 503, 504].includes(error?.status) || error?.name === 'TypeError') void checkReadiness();
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = 'Найти утилиты';
    const active = document.activeElement;
    if (!results.hidden && catalogView.hidden && (active === submitButton || active === document.body)) {
      document.getElementById('results-heading').focus();
    }
  }
});

queryField.addEventListener('input', validateQuery);
for (const example of document.querySelectorAll('[data-query]')) {
  example.addEventListener('click', () => {
    queryField.value = example.dataset.query;
    validateQuery();
    queryField.focus();
  });
}

async function loadCatalog() {
  if (catalogPending || catalogLoaded) return;
  catalogPending = true;
  retryCatalog.disabled = true;
  status(catalogFeedback, 'Загружаем каталог…');
  try {
    const data = await getJson('/api/v1/catalog');
    if (!Array.isArray(data?.tools) || data.tools.length < 1 || data.tools.length !== data.catalog_size) {
      throw new Error('Invalid catalog response');
    }
    const cards = document.createDocumentFragment();
    for (const tool of data.tools) {
      if (typeof tool?.name !== 'string' || typeof tool.description_ru !== 'string') {
        throw new Error('Invalid catalog tool');
      }
      const card = element('li');
      const category = categories.get(tool.category);
      card.append(element('h2', tool.name));
      if (category) card.append(element('small', category));
      card.append(element('p', tool.description_ru));
      const link = documentationLink(tool.source_url, tool.name);
      if (link) card.append(link);
      cards.append(card);
    }
    catalogTools.replaceChildren(cards);
    catalogLoaded = true;
    retryCatalog.hidden = true;
    status(catalogFeedback, 'Каталог загружен.', 'sr-only');
    if (catalogStatus.dataset.state === 'offline') void checkReadiness();
  } catch {
    status(catalogFeedback, 'Не удалось загрузить каталог. Повторите попытку.', 'error');
    retryCatalog.hidden = false;
  } finally {
    catalogPending = false;
    retryCatalog.disabled = false;
  }
}

function renderView() {
  const showCatalog = location.hash === '#catalog';
  const navSearch = document.getElementById('nav-search');
  const navCatalog = document.getElementById('nav-catalog');
  catalogView.hidden = !showCatalog;
  document.getElementById('search-view').hidden = showCatalog;
  (showCatalog ? navSearch : navCatalog).removeAttribute('aria-current');
  (showCatalog ? navCatalog : navSearch).setAttribute('aria-current', 'page');
  document.title = showCatalog ? 'Каталог утилит' : 'Подбор инженерных утилит';
  if (showCatalog) void loadCatalog();
}

retryReadiness.addEventListener('click', checkReadiness);
retryCatalog.addEventListener('click', loadCatalog);
window.addEventListener('hashchange', renderView);
renderView();
void checkReadiness();
