# OnePieceWiki frontend (Next.js + React)

    npm install
    cp .env.local.example .env.local   # BACKEND_URL=http://localhost:8000
    npm run dev                         # http://localhost:3000

The browser only talks to this Next.js app. The routes in `app/api/*` forward
requests to the FastAPI backend:

| Browser calls        | Forwards to (FastAPI) |
|----------------------|-----------------------|
| `POST /api/chat`     | `POST /chat`          |
| `GET /api/arcs`      | `GET /arcs`           |
| `GET /api/document`  | `GET /document`       |

Set `BACKEND_URL=mock` to work on the UI without the backend.
See the root README for the full project.
