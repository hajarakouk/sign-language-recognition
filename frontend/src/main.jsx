import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import CameraPreview from './CameraPreview.jsx'
import ResultAudio from './ResultAudio.jsx'
import './styles.css'

const api = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
const healthLabels = {
  checking: 'Connecting',
  ready: 'Recognition ready',
  offline: 'Recognition offline',
}
const videoExtensions = ['.mp4', '.webm', '.mov', '.avi', '.mkv']
const maxBytes = 12 * 1024 * 1024

function VideoUpload({ onClip, disabled }) {
  const input = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [fileName, setFileName] = useState('')

  function pickFile(file) {
    if (!file || disabled) return
    setFileName(file.name)
    onClip(file)
  }

  return (
    <section className="upload panel" aria-labelledby="upload-title" data-dragging={dragging && !disabled}
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes('Files')) return
        event.preventDefault()
        event.dataTransfer.dropEffect = disabled ? 'none' : 'copy'
        if (!disabled) setDragging(true)
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false)
      }}
      onDrop={(event) => {
        event.preventDefault()
        setDragging(false)
        pickFile(event.dataTransfer.files[0])
      }}>
      <span className="upload-icon" aria-hidden="true"><span /></span>
      <div className="upload-copy">
        <h2 id="upload-title">Upload a video</h2>
        <p id="upload-formats">Drop a clip here or browse for an MP4, WebM, MOV, AVI, or MKV up to 12 MB.</p>
        {fileName && <p className="file-name" title={fileName}>{fileName}</p>}
      </div>
      <input ref={input} type="file" accept={videoExtensions.join(',')} disabled={disabled} hidden
        onChange={(event) => {
          pickFile(event.target.files[0])
          event.target.value = ''
        }} />
      <button className="secondary browse" type="button" disabled={disabled} aria-describedby="upload-formats"
        onClick={() => input.current.click()}>Browse files</button>
    </section>
  )
}

function App() {
  const [health, setHealth] = useState('checking')
  const [check, setCheck] = useState(0)
  const [captureBusy, setCaptureBusy] = useState(false)
  const [pending, setPending] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')
  const request = useRef(null)
  const resultArea = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(5000)])
    async function checkApi() {
      try {
        const response = await fetch(`${api}/health`, { signal })
        const ready = response.ok && (await response.json()).status === 'ok'
        if (!controller.signal.aborted) setHealth(ready ? 'ready' : 'offline')
      } catch {
        if (!controller.signal.aborted) setHealth('offline')
      }
    }
    checkApi()
    return () => controller.abort()
  }, [check])

  useEffect(() => () => request.current?.abort(), [])

  async function recognizeVideo(video) {
    if (request.current) return
    setPrediction(null)
    setError('')
    if (!video.size || video.size > maxBytes) {
      setError('Choose a non-empty video up to 12 MB.')
      resultArea.current?.focus()
      return
    }
    if (!videoExtensions.some((extension) => video.name.toLowerCase().endsWith(extension))) {
      setError('Choose an MP4, WebM, MOV, AVI, or MKV file.')
      resultArea.current?.focus()
      return
    }

    const controller = new AbortController()
    request.current = controller
    setPending(true)
    const form = new FormData()
    form.append('video', video)

    try {
      const response = await fetch(`${api}/predict`, {
        method: 'POST',
        body: form,
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(45000)]),
      })
      const result = await response.json()
      if (response.ok) {
        setPrediction(result)
      } else {
        setError(typeof result.detail === 'string' ? result.detail : 'Could not analyze the video.')
      }
    } catch {
      if (!controller.signal.aborted) setError('Could not analyze the video. Check the connection and try again.')
    } finally {
      request.current = null
      if (!controller.signal.aborted) {
        setPending(false)
        resultArea.current?.focus()
      }
    }
  }

  return (
    <div className="shell">
      <header className="bar">
        <span className="brand">SignAI<span>.</span></span>
        <div className="connection">
          <span className="status" data-state={health} role="status">{healthLabels[health]}</span>
          {health === 'offline' && <button className="secondary" type="button" onClick={() => {
            setHealth('checking')
            setCheck((current) => current + 1)
          }}>Retry</button>}
        </div>
      </header>
      <main>
        <div className="page-heading">
          <h1>ASL recognition</h1>
          <p>Record a single sign or upload a short video.</p>
        </div>
        <div className="workbench">
          <CameraPreview onClip={recognizeVideo} busy={pending} onCaptureChange={setCaptureBusy} />
          <section className="result panel" ref={resultArea} tabIndex={-1} aria-labelledby="result-title">
            <header className="panel-heading"><h2 id="result-title">Recognition result</h2></header>
            <div className="result-body">
              <div className="result-message" role="status">
                {pending && <p className="result-title">Analyzing video…</p>}
                {!pending && !prediction && !error && <>
                  <p className="result-title">No result yet</p>
                  <p>The recognized sign will appear here.</p>
                </>}
                {prediction && <>
                  <p className="result-title" data-match={prediction.label !== 'unknown'}>{prediction.text}</p>
                  {prediction.label === 'unknown' && <p>Try another clip with both hands in view.</p>}
                  {prediction.distance !== null && <p className="result-distance">DTW distance <strong>{prediction.distance.toFixed(3)}</strong></p>}
                </>}
              </div>
              {error && <p className="error" role="alert">{error}</p>}
            </div>
            <ResultAudio key={prediction?.label} label={prediction?.label} />
          </section>
        </div>
        <VideoUpload onClip={recognizeVideo} disabled={pending || captureBusy} />
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
