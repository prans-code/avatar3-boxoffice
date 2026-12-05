# Key-hiding relay (Cloudflare Worker)

The dashboard is a public page, so it cannot hold the TMDB key. This small Worker holds the key as an encrypted secret, calls TMDB for the page and returns only the fields the forecaster needs. Cloudflare's free plan allows 100,000 requests a day, far more than this needs.

- `GET /search?q=dune`: up to 10 films (id, title, release date).
- `GET /film?id=1170608`: one film's details, US release dates, director and top three cast, and its series.

Only the dashboard's own address (`https://prans-code.github.io`) may call it from a browser. Change `ALLOWED_ORIGINS` in `worker.js` if the dashboard moves. This check stops other websites using it, but not someone calling it directly with a tool, so the Worker returns only basic film details and caches answers for 6 hours.

## Set it up (about 15 minutes, once)

You need Node.js (already on this PC) and a free Cloudflare account.

1. Create a free account at **dash.cloudflare.com/sign-up** with your email address. Verify it from the email Cloudflare sends.
2. Open PowerShell in this folder: in File Explorer open `E:\Claude\Projects\github-portfolio\avatar3-boxoffice\relay`, click the address bar, type `powershell` and press Enter.
3. Sign in Wrangler (Cloudflare's tool) to your account. A browser tab opens; click **Allow**:
   ```powershell
   npx wrangler login
   ```
4. Publish the Worker:
   ```powershell
   npx wrangler deploy
   ```
   The last lines show the Worker's address, ending in `.workers.dev` (for example `https://boxoffice-relay.your-name.workers.dev`). Copy it.
5. Store your TMDB key as an encrypted secret. When asked, paste the key and press Enter. It is not saved in any file:
   ```powershell
   npx wrangler secret put TMDB_API_KEY
   ```
6. Send the Worker's address to Claude, or paste it between the quotes in `const RELAY_URL = '';` in `dashboard/index.html`.

To check it works, open the dashboard's published page, go to **Forecast any film** and search for a title.
