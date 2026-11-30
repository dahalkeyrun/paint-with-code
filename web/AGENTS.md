# web

`app.py` is FastAPI. `static/` is plain HTML, CSS and JavaScript with no build step and no CDN.

Do
- Keep the server on 127.0.0.1. It has no login.
- Show text with `textContent` (the `el()` helper does this). Show model SVG only as PNG.
- Validate every path and name. Add a test in `tests/test_web.py` for each new endpoint.
- Keep rating blind: no method, run or file name may reach the browser before the vote.
- Label hand-coded, setup-check and training-sample runs clearly, and keep them out of Compare and Rate.
- Open the page in a browser and look at it after changing it.

Do not
- Use `innerHTML`, save uploads, expose the server publicly, or add a framework.
- Show a bare reward without saying it is a proxy.
