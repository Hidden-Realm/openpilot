import { GxNotice } from "./notice.js"
import { formatBytes } from "./recording-data.js"
import { requestJson } from "./startup.js"

const NAME = /^[\w-][\w\-. ]{0,127}\.mp4$/
const WHEEL = /^drive-clip-(\d{4})-(\d{2})-(\d{2})--(\d{2})-(\d{2})-(\d{2})\.mp4$/

export function validClips(value) {
  return value?.schemaVersion === 1 && Number.isSafeInteger(value.waiting) && value.waiting >= 0 && Array.isArray(value.clips) &&
    value.clips.every(clip => typeof clip?.name === "string" && NAME.test(clip.name) &&
      Number.isSafeInteger(clip.size) && clip.size >= 0 && Number.isSafeInteger(clip.time))
}

export function clipLabel(clip) {
  const parts = clip.name.match(WHEEL)?.slice(1).map(Number)
  if (!parts) return clip.name
  return new Date(parts[0], parts[1] - 1, parts[2], parts[3], parts[4], parts[5]).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })
}

export const clipUrl = name => `./api/clips/media/${encodeURIComponent(name)}`

export const SavedClips = {
  components: { GxNotice },
  props: { unauthorized: { type: Function, required: true }, remote: { type: Boolean, default: false } },
  data: () => ({ clips: [], waiting: 0, error: "", playing: "" }),
  mounted() {
    this.visibility = () => { if (document.hidden) this.playing = ""; else this.load() }
    document.addEventListener("visibilitychange", this.visibility)
    this.load()
  },
  beforeUnmount() { document.removeEventListener("visibilitychange", this.visibility); this.request?.abort() },
  methods: {
    clipLabel, clipUrl, formatBytes,
    async load() {
      this.request?.abort()
      const request = this.request = new AbortController()
      try {
        const result = await requestJson("./api/clips", { request: { signal: request.signal } })
        if (request.signal.aborted) return
        if (!validClips(result)) throw new Error("Saved clips could not be read.")
        this.clips = result.clips
        this.waiting = result.waiting
        this.error = ""
      } catch (error) {
        if (request.signal.aborted) return
        if (error.status === 401) this.unauthorized()
        else this.error = error.message || "Saved clips are unavailable."
      }
    },
  },
  template: `
    <section v-if="clips.length || waiting || error" class="gx-card gx-recordings__list" aria-label="Saved clips">
      <header class="gx-route-workspace__file-head" style="padding:12px"><h2>Clips</h2><button type="button" class="gx-btn gx-btn--tonal" @click="load">Refresh</button></header>
      <GxNotice v-if="error" tone="danger">{{ error }}</GxNotice>
      <p v-if="waiting" class="gx-note" style="padding:0 12px" role="status">{{ waiting }} {{ waiting === 1 ? "clip" : "clips" }} waiting. They are made while the car is off.</p>
      <article v-for="clip in clips" :key="clip.name" class="gx-recordings__row gx-list-row">
        <div class="gx-recordings__drive"><span class="gx-recordings__name"><span class="gx-row__label" translate="no">{{ clipLabel(clip) }}</span></span><span class="gx-row__desc">{{ formatBytes(clip.size) }}</span></div>
        <div v-if="!remote" class="gx-route-workspace__shortcuts">
          <button type="button" class="gx-btn gx-btn--tonal" :aria-expanded="playing === clip.name" @click="playing = playing === clip.name ? '' : clip.name"><i class="bi bi-play-circle" aria-hidden="true"></i>{{ playing === clip.name ? "Close" : "Play" }}</button>
          <a class="gx-btn gx-btn--tonal" :href="clipUrl(clip.name)" :download="clip.name"><i class="bi bi-download" aria-hidden="true"></i>Download</a>
        </div>
        <video v-if="playing === clip.name" style="width:100%" controls autoplay playsinline :src="clipUrl(clip.name)"></video>
      </article>
      <p v-if="remote && clips.length" class="gx-note" style="padding:0 12px">Open Galaxy on your comma's network to play or download clips.</p>
    </section>`,
}
