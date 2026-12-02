import React, { useEffect, useRef, useState } from 'react'

function stopStream(stream) {
  stream?.getTracks().forEach((track) => track.stop())
}

const recordingTypes = ['video/webm;codecs=vp8', 'video/mp4', 'video/webm']
const maxRecordingMs = 8000

export default function CameraPreview({ onClip, busy, onCaptureChange }) {
  const video = useRef(null)
  const stream = useRef(null)
  const request = useRef(null)
  const recorder = useRef(null)
  const timer = useRef(null)
  const [state, setState] = useState('idle')
  const [recording, setRecording] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => () => {
    request.current = null
    clearTimeout(timer.current)
    recorder.current = null
    stopStream(stream.current)
  }, [])

  function stopCamera() {
    request.current = null
    const active = recorder.current
    recorder.current = null
    clearTimeout(timer.current)
    if (active && active.state !== 'inactive') active.stop()
    setRecording(false)
    onCaptureChange(false)
    stopStream(stream.current)
    stream.current = null
    if (video.current) video.current.srcObject = null
    setState('idle')
  }

  async function startCamera() {
    if (busy || request.current || stream.current) return
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access requires HTTPS or localhost.')
      return
    }

    const currentRequest = Symbol()
    request.current = currentRequest
    setState('pending')
    onCaptureChange(true)

    try {
      const camera = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24, max: 30 } },
        audio: false,
      })
      if (request.current !== currentRequest) {
        stopStream(camera)
        return
      }
      stream.current = camera
      video.current.srcObject = camera
      camera.getVideoTracks().forEach((track) => {
        track.addEventListener('ended', () => {
          if (stream.current !== camera) return
          stopCamera()
          setError('The camera disconnected. Reconnect it and try again.')
        }, { once: true })
      })
      request.current = null
      setState('active')
      record()
    } catch (cause) {
      if (request.current !== currentRequest) return
      stopCamera()
      setError(cause.name === 'NotAllowedError'
        ? 'Allow camera access in your browser, then try again.'
        : 'The camera is unavailable. Check the connection and try again.')
    }
  }

  function stopRecording() {
    clearTimeout(timer.current)
    if (recorder.current?.state === 'recording') recorder.current.stop()
  }

  function record() {
    if (!stream.current || recorder.current || busy) return
    setError('')
    if (!window.MediaRecorder) {
      setError('This browser cannot record video. You can upload a clip below.')
      onCaptureChange(false)
      return
    }
    try {
      const mimeType = recordingTypes.find((type) => MediaRecorder.isTypeSupported(type))
      const active = new MediaRecorder(stream.current, mimeType ? { mimeType } : undefined)
      const chunks = []
      active.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data)
      }
      active.onstop = () => {
        if (recorder.current !== active) return
        recorder.current = null
        clearTimeout(timer.current)
        setRecording(false)
        onCaptureChange(false)
        const type = active.mimeType || chunks[0]?.type || 'video/webm'
        const extension = type.startsWith('video/mp4') ? 'mp4' : 'webm'
        onClip(new File(chunks, `camera.${extension}`, { type }))
      }
      active.onerror = () => {
        if (recorder.current !== active) return
        recorder.current = null
        clearTimeout(timer.current)
        setRecording(false)
        onCaptureChange(false)
        setError('Recording failed. Try again or upload a video below.')
      }
      active.start()
      recorder.current = active
      setRecording(true)
      onCaptureChange(true)
      timer.current = setTimeout(stopRecording, maxRecordingMs)
    } catch {
      onCaptureChange(false)
      setError('Could not start recording. You can upload a video below.')
    }
  }

  const cameraStatus = recording ? 'Recording' : state === 'active' ? 'Camera on'
    : state === 'pending' ? 'Waiting for camera permission' : 'Camera off'

  return (
    <section className="camera panel" aria-labelledby="camera-title">
      <header className="panel-heading">
        <h2 id="camera-title">Camera</h2>
        <span className="status" data-state={recording ? 'recording' : state} role="status">{cameraStatus}</span>
      </header>
      <div className="camera-frame">
        <video ref={video} autoPlay muted playsInline hidden={state !== 'active'} aria-label="Live camera preview" />
        {state !== 'active' && <div className="camera-placeholder">
          <span className="frame-guide" aria-hidden="true" />
          <strong>{state === 'pending' ? 'Allow camera access' : 'Your camera preview'}</strong>
          <span>Keep your face and both hands in frame.</span>
        </div>}
      </div>
      <footer className="camera-footer">
        <div className="camera-actions">
          {state === 'active' && <button className="primary" type="button" disabled={busy}
            onClick={recording ? stopRecording : record}>
            {recording ? 'Stop and analyze' : 'Record sign'}
          </button>}
          <button className={state === 'idle' ? 'primary' : 'secondary'} type="button" disabled={busy && state === 'idle'}
            onClick={state === 'idle' ? startCamera : stopCamera}>
            {state === 'active' ? 'Turn off camera' : state === 'pending' ? 'Cancel' : 'Turn on camera and record'}
          </button>
        </div>
        <span className="camera-limit">Up to 8 seconds</span>
        {error && <p className="error" role="alert">{error}</p>}
      </footer>
    </section>
  )
}
