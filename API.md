# Screenshot import API

Build and run a single worker. The API has no built-in authentication. Expose it behind an authenticated same-origin proxy with request rate and body limits. Disable access logs for job paths or redact job IDs.

```sh
docker build -t sekai-card-id:fp32 .
docker run --rm -p 127.0.0.1:8000:8000 sekai-card-id:fp32
```

For local development, install `.[api]` and run `uvicorn sekai_card_id.api:app`. Interactive docs are at `/docs`.

## Browser integration

```js
async function importCards(files, progress) {
  const data = new FormData()
  for (const file of files) data.append("files", file)
  const response = await fetch("/scan", { method: "POST", body: data })
  if (!response.ok) throw new Error(`Upload failed (${response.status})`)
  const { url } = await response.json()
  for (;;) {
    const poll = await fetch(url)
    if (!poll.ok) throw new Error(`Job unavailable (${poll.status})`)
    const job = await poll.json()
    progress(job.processed, job.total)
    if (job.status === "done") return job.result
    if (job.status === "failed") throw new Error(job.error)
    await new Promise(resolve => setTimeout(resolve, 750))
  }
}
```

- `POST /scan` accepts up to 40 repeated multipart `files` fields. Include Content-Length and keep the entire request within 64 MiB. The response is HTTP 202 with an opaque job ID and polling URL. Treat the URL as private. On HTTP 429 retry after the indicated delay.
- `GET /scan/{id}` reports queued, running, done or failed. The result uses the CLI's cards, uncertain, skipped and detections fields. Each screenshot has a zero-based input index, detection count and rejection reason. Invalid images and non-list screens are reported individually as `invalid_image` and `not_card_list`. Use static JPEG, PNG or WebP up to 10 megapixels. Cards are deduplicated across a batch. Confirm uncertain matches before importing.
- Jobs run serially. At most three uploads or jobs are active. Uploaded data may spool to temporary storage during parsing. The service retains results in memory for ten minutes, with a cap of 100 jobs including active ones. Restarts drop jobs. Use one process and replica until the queue and results are shared.

## Runtime

The service loads the rolling GitHub release at startup, verifies both fp32 checksums and checks for changes hourly. A failed refresh keeps the previous snapshot. Each job uses one snapshot. For offline use mount a directory containing manifest.json, gallery-fp32.tar.gz and embedder-fp32.onnx and set SEKAI_RELEASE_DIR to its container path. Provide writable temporary space at /tmp.

GET /healthz returns the loaded gallery content hash. Tiny-first is enabled. ONNX CPU fallback uses batch size 4 and six threads by default. Set SEKAI_THREADS to adjust the thread count.
