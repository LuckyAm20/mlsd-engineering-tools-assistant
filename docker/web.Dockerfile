FROM node:24-bookworm-slim

WORKDIR /app
COPY web ./web

USER node
EXPOSE 3000
CMD ["node", "web/server.mjs"]
