/* Key-hiding relay for the dashboard's "Forecast any film" search (Cloudflare Worker).

   The dashboard is a public page, so it cannot hold the TMDB key. This Worker holds the
   key as an encrypted secret (TMDB_API_KEY), calls TMDB on the page's behalf and returns
   only the fields the forecaster needs. No images, overviews or other TMDB content.

   GET /search?q=title      up to 10 matching films: id, title, release date
   GET /film?id=123         one film (details, US release dates, top credits) and its collection
   GET /upcoming            up to 60 films opening in US cinemas in the next 12 months, most anticipated first

   Only the dashboard's own web addresses (GitHub Pages and Vercel) may call it (ALLOWED_ORIGINS). Responses are cached
   at Cloudflare for 6 hours to save TMDB requests. See relay/README.md to deploy. */

const ALLOWED_ORIGINS = ['https://prans-code.github.io', 'https://avatar3-boxoffice.vercel.app', 'http://127.0.0.1:18437', 'http://localhost:18437'];
const API = 'https://api.themoviedb.org/3';
const CACHE_SECONDS = 6 * 3600;

function cors(origin) {
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'GET, OPTIONS',
    'Vary': 'Origin',
  };
}

async function tmdb(env, path, params) {
  const url = new URL(API + path);
  Object.entries(params || {}).forEach(([k, v]) => url.searchParams.set(k, v));
  url.searchParams.set('api_key', env.TMDB_API_KEY);
  const r = await fetch(url.toString(), { cf: { cacheTtl: CACHE_SECONDS, cacheEverything: true } });
  if (r.status === 404) return null;
  if (!r.ok) throw new Error('TMDB ' + r.status);
  return r.json();
}

function slimFilm(m) {
  const cred = m.credits || {};
  return {
    id: m.id, title: m.title, original_title: m.original_title, release_date: m.release_date,
    budget: m.budget, runtime: m.runtime, original_language: m.original_language,
    genres: (m.genres || []).map((g) => ({ name: g.name })),
    production_companies: (m.production_companies || []).map((c) => ({ name: c.name })),
    belongs_to_collection: m.belongs_to_collection ? { id: m.belongs_to_collection.id, name: m.belongs_to_collection.name } : null,
    release_dates: { results: ((m.release_dates || {}).results || []).filter((c) => c.iso_3166_1 === 'US') },
    credits: {
      crew: (cred.crew || []).filter((c) => c.job === 'Director').slice(0, 2).map((c) => ({ id: c.id, name: c.name, job: c.job })),
      cast: (cred.cast || []).slice().sort((a, b) => (a.order ?? 99) - (b.order ?? 99)).slice(0, 3)
        .map((c) => ({ id: c.id, name: c.name, order: c.order })),
    },
  };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get('Origin') || '';
    if (!ALLOWED_ORIGINS.includes(origin)) return new Response('Forbidden', { status: 403 });
    if (request.method === 'OPTIONS') return new Response(null, { headers: cors(origin) });
    if (request.method !== 'GET') return new Response('Method not allowed', { status: 405, headers: cors(origin) });
    const url = new URL(request.url);
    const json = (data, status) => new Response(JSON.stringify(data), {
      status: status || 200,
      headers: { ...cors(origin), 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=3600' },
    });
    try {
      if (url.pathname === '/search') {
        const q = (url.searchParams.get('q') || '').trim().slice(0, 100);
        if (q.length < 2) return json({ results: [] });
        const res = await tmdb(env, '/search/movie', { query: q, include_adult: 'false', language: 'en-US', region: 'US' });
        return json({ results: ((res || {}).results || []).slice(0, 10).map((m) => ({ id: m.id, title: m.title, release_date: m.release_date })) });
      }
      if (url.pathname === '/film') {
        const id = parseInt(url.searchParams.get('id'), 10);
        if (!(id > 0)) return json({ error: 'bad id' }, 400);
        const m = await tmdb(env, '/movie/' + id, { append_to_response: 'credits,release_dates', language: 'en-US' });
        if (!m) return json({ error: 'not found' }, 404);
        let collection = null;
        if (m.belongs_to_collection) {
          const c = await tmdb(env, '/collection/' + m.belongs_to_collection.id, { language: 'en-US' });
          if (c) collection = { id: c.id, parts: (c.parts || []).map((p) => ({ id: p.id, title: p.title, release_date: p.release_date })) };
        }
        return json({ film: slimFilm(m), collection: collection });
      }
      if (url.pathname === '/upcoming') {
        const day = (d) => d.toISOString().slice(0, 10), now = new Date(), end = new Date(now.getTime() + 365 * 864e5);
        const pages = await Promise.all([1, 2, 3].map((page) => tmdb(env, '/discover/movie', {
          region: 'US', language: 'en-US', include_adult: 'false', sort_by: 'popularity.desc', with_release_type: '2|3',
          'release_date.gte': day(now), 'release_date.lte': day(end), page: String(page) })));
        const seen = new Set(), films = [];
        for (const m of pages.flatMap((r) => (r || {}).results || [])) {
          // skip re-releases of old films: keep only films first released in the window
          if (seen.has(m.id) || !m.release_date || m.release_date <= day(now) || m.release_date > day(end)) continue;
          seen.add(m.id); films.push({ id: m.id, title: m.title, release_date: m.release_date });
        }
        return json({ results: films.slice(0, 60) });
      }
      return json({ error: 'not found' }, 404);
    } catch (e) {
      return json({ error: 'TMDB request failed' }, 502); // never echo the URL: it holds the key
    }
  },
};
