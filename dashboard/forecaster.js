/* Forecast any film's US opening weekend in the browser.
   A line-by-line copy of src/forecaster.py (itself a copy of the rules in src/build.py);
   tests/check_forecaster.py runs both on the same films and fails if they disagree.
   Works in the browser (window.BoxForecaster) and in Node (require). */
(function (root) {
  'use strict';
  const GENRES = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary', 'Drama',
    'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Mystery', 'Romance',
    'Science Fiction', 'Thriller', 'War', 'Western'];
  const RATINGS = ['G', 'PG', 'PG-13', 'R'];
  const STUDIO_RULES = [
    ['Disney', /walt disney|disney|pixar|marvel studios|lucasfilm|20th century studios|searchlight/],
    ['Fox', /twentieth century fox|20th century fox|fox 2000|fox searchlight/],
    ['Warner', /warner bros|new line|dc films|dc entertainment|legendary/],
    ['Universal', /universal|illumination|focus features|dreamworks animation/],
    ['Sony', /columbia pictures|sony pictures|screen gems|tristar|tri-star/],
    ['Paramount', /paramount|nickelodeon movies/],
    ['Lionsgate', /lionsgate|lions gate|summit entertainment/],
  ];
  const DAY = 86400000;
  const norm = (t) => String(t).toLowerCase().replace(/&/g, 'and').replace(/[^a-z0-9]+/g, ' ').trim();
  const utc = (y, m, d) => Date.UTC(y, m - 1, d);
  const parse = (iso) => Date.parse(iso.slice(0, 10) + 'T00:00:00Z');
  const iso = (t) => new Date(t).toISOString().slice(0, 10);
  const pyWeekday = (t) => (new Date(t).getUTCDay() + 6) % 7; // Monday = 0, as in Python

  function usRelease(m) {
    let d = null, cert = null;
    (((m.release_dates || {}).results) || []).forEach((c) => {
      if (c.iso_3166_1 !== 'US') return;
      const rels = (c.release_dates || []).slice().sort((a, b) => (a.release_date < b.release_date ? -1 : a.release_date > b.release_date ? 1 : 0));
      const th = rels.filter((r) => r.type === 2 || r.type === 3);
      if (th.length) d = th[0].release_date.slice(0, 10);
      const certs = rels.map((r) => (r.certification || '').trim()).filter(Boolean);
      cert = certs.length ? certs[0] : null;
    });
    if (d === null && m.release_date) d = m.release_date.slice(0, 10);
    return [d ? parse(d) : null, cert];
  }
  function studioGroup(m) {
    for (const c of m.production_companies || []) {
      for (const [g, re] of STUDIO_RULES) if (re.test((c.name || '').toLowerCase())) return g;
    }
    return 'Other';
  }
  const thanksgiving = (y) => { const n1 = utc(y, 11, 1); return n1 + (((3 - pyWeekday(n1)) % 7 + 7) % 7 + 21) * DAY; };
  const memorial = (y) => { const m31 = utc(y, 5, 31); return m31 - pyWeekday(m31) * DAY; };
  function holidayWindow(t) {
    const y = new Date(t).getUTCFullYear();
    const w = [[memorial(y) - 6 * DAY, memorial(y)], [utc(y, 6, 28), utc(y, 7, 6)],
      [thanksgiving(y) - 3 * DAY, thanksgiving(y) + 3 * DAY], [utc(y, 12, 15), utc(y, 12, 31)]];
    return w.some((p) => p[0] <= t && t <= p[1]) ? 1 : 0;
  }

  function Forecaster(model, lookups, nobudget) {
    this.model = model;
    this.nobudget = nobudget || null;
    this.cpi = lookups.cpi;
    this.films = lookups.films;
    this.people = {};
    Object.keys(lookups.people).forEach((k) => { this.people[k] = lookups.people[k].map((r) => [parse(r[0]), r[1]]); });
  }

  Forecaster.prototype.features = function (m, collection) {
    const [d, cert] = usRelease(m);
    if (d === null) throw new Error('no release date');
    const year = new Date(d).getUTCFullYear(), month = new Date(d).getUTCMonth() + 1;
    const fac = this.cpi[year] != null ? this.cpi[year] : 1.0;
    const f = {};
    let budget = +(m.budget || 0);
    budget = budget >= 10000 ? budget : null;
    f.log_budget_real = budget ? Math.log(budget * fac) : null;
    f.budget_known = budget ? 1 : 0;
    const rt = m.runtime || null;
    f.runtime = rt && rt >= 40 ? +rt : null;
    f.month = month;
    f.weekday = pyWeekday(d);
    f.holiday_window = holidayWindow(d);
    f.summer = month >= 5 && month <= 8 ? 1 : 0;
    const names = new Set((m.genres || []).map((g) => g.name));
    GENRES.forEach((g) => { f['genre_' + norm(g).replace(/ /g, '_')] = names.has(g) ? 1 : 0; });
    f.rating = RATINGS.indexOf(cert) >= 0 ? cert : 'Other/unrated';
    f.studio = studioGroup(m);
    f.original_language_en = m.original_language === 'en' ? 1 : 0;

    let prev = null;
    Object.assign(f, { in_collection: 0, sequel_number: 1, prev_log_opening_real: null, days_since_prev: null });
    if (m.belongs_to_collection && collection) {
      f.in_collection = 1;
      const parts = (collection.parts || []).filter((p) => p.release_date && p.id !== m.id)
        .map((p) => [parse(p.release_date), p.id, p.title])
        .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const earlier = parts.filter((p) => p[0] < d);
      if (earlier.length) {
        const [pdate, pid, ptitle] = earlier[earlier.length - 1];
        prev = { id: pid, date: iso(pdate), title: ptitle };
        f.sequel_number = earlier.length + 1;
        f.prev_log_opening_real = this.films[pid] != null ? this.films[pid] : null;
        f.days_since_prev = Math.round((d - pdate) / DAY);
      }
    }
    f.is_sequel = f.sequel_number > 1 ? 1 : 0;

    const cred = m.credits || {};
    const dirs = (cred.crew || []).filter((c) => c.job === 'Director').map((c) => c.id).slice(0, 2);
    const cast = (cred.cast || []).slice().sort((a, b) => (a.order == null ? 99 : a.order) - (b.order == null ? 99 : b.order)).slice(0, 3).map((c) => c.id);
    const prior = (pid) => {
      const v = (this.people[pid] || []).filter((r) => r[0] < d && r[1] != null).map((r) => r[1]);
      return [v.length ? v.reduce((s, y) => s + y, 0) / v.length : null, v.length];
    };
    const dp = dirs.map(prior), dm = dp.filter((x) => x[1]).map((x) => x[0]);
    f.director_prior_log_opening = dm.length ? dm.reduce((s, y) => s + y, 0) / dm.length : null;
    f.director_prior_films = dp.reduce((s, x) => s + x[1], 0);
    const cp = cast.map(prior), cm = cp.filter((x) => x[1]).map((x) => x[0]);
    f.cast_prior_log_opening_mean = cm.length ? cm.reduce((s, y) => s + y, 0) / cm.length : null;
    f.cast_prior_log_opening_max = cm.length ? Math.max.apply(null, cm) : null;
    f.cast_prior_films = cp.reduce((s, x) => s + x[1], 0);

    return [f, { tmdb_id: m.id, title: m.title, us_release: iso(d), budget_usd: budget, previous: prev }];
  };

  function treeValue(tr, x) {
    if (!tr.n.length) return tr.v[0];
    let i = 0;
    for (;;) {
      const nd = tr.n[i], fv0 = x[nd[0]], flags = nd[2], cat = flags & 1, defLeft = (flags >> 1) & 1, miss = (flags >> 2) & 3;
      let left;
      if (cat) {
        if (fv0 == null || Number.isNaN(fv0)) left = miss === 2 ? false : nd[1].indexOf(0) >= 0;
        else left = fv0 >= 0 && nd[1].indexOf(Math.trunc(fv0)) >= 0;
      } else {
        let fv = fv0 == null ? NaN : fv0;
        if (miss !== 2 && Number.isNaN(fv)) fv = 0;
        if ((miss === 1 && Math.abs(fv) <= 1e-35) || (miss === 2 && Number.isNaN(fv))) left = !!defLeft;
        else left = fv <= nd[1];
      }
      const nx = left ? nd[3] : nd[4];
      if (nx < 0) return tr.v[~nx];
      i = nx;
    }
  }

  // main model when the budget is known, else the no-budget twin (src/train_nobudget.py)
  Forecaster.prototype.predict = function (f, which) {
    if (which == null) which = f.budget_known || !this.nobudget ? 'main' : 'no-budget';
    const M = which === 'main' ? this.model : this.nobudget;
    const x = M.features.map((k) => (M.cats[k] ? M.cats[k].indexOf(f[k]) : f[k]));
    const ens = (trees) => trees.reduce((s, t) => s + treeValue(t, x), 0);
    const p = ens(M.point), a = ens(M.lo), b = ens(M.hi);
    return { forecast: Math.exp(p) / 1e6, low: Math.exp(Math.min(a, b) - M.q) / 1e6, high: Math.exp(Math.max(a, b) + M.q) / 1e6, model: which };
  };

  const api = { Forecaster: Forecaster, holidayWindow: holidayWindow };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.BoxForecaster = api;
})(typeof window !== 'undefined' ? window : this);
