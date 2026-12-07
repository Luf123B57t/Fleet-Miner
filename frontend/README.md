# Fleet Miner React T-027 Demo

The React client implements the T-027 Create Run and Processing Status workflow.
It communicates only with the FastAPI transport under `/api`.

## Local demo

Start the backend from the repository root:

```bash
source .venv/bin/activate
python -m uvicorn fleet_miner.api.main:app --reload --port 8000
```

Then start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the frontend at http://localhost:5173. API documentation is available at
http://127.0.0.1:8000/docs. Vite proxies `/api` to the local FastAPI server.
