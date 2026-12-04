# Deploy the Road Twin Console

The site is a static folder (`dist/`): `index.html`, `data/*.json`, `three.min.js`, `live_router.js`. No server code and no build step on the host.
First load is about 7 MB (about 2 MB gzipped). The router data (7 MB) and the 3D terrain (5 MB) load only when you open those tabs.

Rebuild after any change: `python a4/a4_build_site.py`

**Netlify Drop (2 minutes):** open https://app.netlify.com/drop, drag the `dist` folder in, share the link.
**GitHub Pages:** push the contents of `dist/` to a repo, Settings, Pages, deploy from branch, root.
**Vercel:** `npx vercel dist --prod`.
**Local:** `python3 -m http.server -d dist 8000`, then open http://localhost:8000. Opening index.html by double-click will not work, because the browser blocks file fetches.

Note: it is too large (19.5 MB total) to publish as a single Claude artifact (16 MB limit); use one of the hosts above.
