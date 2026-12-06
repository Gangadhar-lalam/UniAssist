# UniAssist Admin Document Management Update

## Files
- `api/main.py` — preserves existing chat endpoints and mounts admin routes.
- `api/admin_documents.py` — token-protected PDF upload, duplicate detection, review, approval/rejection and document listing.
- `frontend/src/App.jsx` — adds the Admin view while preserving the chat UI.
- `frontend/src/App.css` — adds admin dashboard styling.

## Install
1. Back up your current files.
2. Copy these files into the same paths in `C:\PROJECT\university_assistant`, replacing the matching files.
3. In the project venv, run: `pip install python-multipart`
4. Add this line to the existing `.env` file (do not remove other variables):
   `UNIASSIST_ADMIN_TOKEN=replace_with_a_long_random_secret`
   Use a private random value, at least 32 characters. Do not share it or commit `.env`.
5. Ensure `.gitignore` contains `.env` and `data/admin_staging/`.
6. Restart FastAPI and Vite.

## Run
Backend (project root): `uvicorn api.main:app --reload`
Frontend (frontend folder): `npm run dev`

Open UniAssist and click **Admin**. Enter the token from `.env`.

## Workflow
- Upload endpoint accepts PDF files up to 30 MB.
- SHA-256 exact duplicates are skipped.
- Same-path documents are treated as possible version updates and require explicit approval.
- Similar documents under another filename are flagged and require explicit approval before adding separately.
- Approval re-parses, chunks, embeds, then stores the document. Existing chunks are replaced only for the approved document ID.
- Rejection removes the staged upload and leaves the vector database unchanged.
- Staged files are stored under `data/admin_staging/`; add this directory to `.gitignore`.

## Security note
This is a local-development admin-token gate. For internet deployment, use HTTPS and proper user authentication/authorization, rate limiting, and secure secret management. Do not expose the development API directly to the public internet.
