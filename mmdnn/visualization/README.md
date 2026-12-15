# Visualize Neural Networks

## Prepare

    npm install

## Run

    node app.js

The browser loads D3 and Dagre from HTTPS URLs pinned by version and Subresource
Integrity. Update the version and integrity value together in `index.html`.

## Test layer details

From this directory, start a local test server:

    python3 -m http.server 8000 --bind 127.0.0.1

Open `http://127.0.0.1:8000/test/layer-config.html` to test the Express-served
script, and append `?standalone` to the URL to test the directly opened
version. Both runs should display `PASS`.