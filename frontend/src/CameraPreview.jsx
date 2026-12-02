import React, { useEffect, useRef, useState } from 'react'

function stopStream(stream) {
  stream?.getTracks().forEach((track) => track.stop())
}

const recordingTypes = ['video/webm;codecs=vp8', 'video/mp4', 'video/webm']
const maxRecordingMs = 8000

export default function CameraPreview({ onClip, busy, recording, setRecording }) {
  const video = useRef(null)
  const stream = useRef(null)
  const request = useRef(null)
  const recorder = useRef(null)
  const timer = useRef(null)
  const [state, setState] = useState('idle')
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
    stopStream(stream.current)
    stream.current = null
    if (video.current) video.current.srcObject = null
    setState('idle')
  }

  async function startCamera() {
    if (request.current || stream.current) return
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('La caméra nécessite une page HTTPS ou une adresse localhost.')
      return
    }

    const currentRequest = Symbol()
    request.current = currentRequest
    setState('pending')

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
          setError('La caméra s’est déconnectée. Rebranche-la puis réessaie.')
        }, { once: true })
      })
      request.current = null
      setState('active')
    } catch (cause) {
      if (request.current !== currentRequest) return
      stopCamera()
      setError(cause.name === 'NotAllowedError'
        ? 'Autorise la caméra dans le navigateur, puis réessaie.'
        : 'La caméra est inaccessible. Vérifie qu’elle est branchée et disponible.')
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
      setError('L’enregistrement est indisponible dans ce navigateur. Tu peux choisir une vidéo.')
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
        const type = active.mimeType || chunks[0]?.type || 'video/webm'
        const extension = type.startsWith('video/mp4') ? 'mp4' : 'webm'
        onClip(new File(chunks, `camera.${extension}`, { type }))
      }
      active.onerror = () => {
        if (recorder.current !== active) return
        recorder.current = null
        clearTimeout(timer.current)
        setRecording(false)
        setError('L’enregistrement a échoué. Réessaie ou choisis une vidéo.')
      }
      active.start()
      recorder.current = active
      setRecording(true)
      timer.current = setTimeout(stopRecording, maxRecordingMs)
    } catch {
      setError('Impossible d’enregistrer la caméra. Tu peux choisir une vidéo.')
    }
  }

  return (
    <section className="camera" aria-labelledby="camera-title">
      <div>
        <h2 id="camera-title">Aperçu caméra</h2>
        <p>Enregistre un seul signe, pendant 8 secondes maximum. Seul le clip est envoyé à l’API.</p>
        <div className="camera-actions">
          <button className={state === 'idle' ? 'primary' : 'secondary'} type="button"
            onClick={state === 'idle' ? startCamera : stopCamera}>
            {state === 'active' ? 'Arrêter la caméra' : state === 'pending' ? 'Annuler' : 'Activer la caméra'}
          </button>
          {state === 'active' && <button className="primary" type="button" disabled={busy}
            onClick={recording ? stopRecording : record}>
            {recording ? 'Arrêter et analyser' : 'Enregistrer'}
          </button>}
        </div>
        <p role="status">
          {recording ? 'Enregistrement en cours…' : state === 'active' ? 'Caméra active.' : state === 'pending' ? 'En attente de l’autorisation du navigateur.' : ''}
        </p>
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      <div className="camera-frame">
        <video ref={video} autoPlay muted playsInline hidden={state !== 'active'} aria-label="Aperçu vidéo de la caméra" />
        {state !== 'active' && <span>Caméra désactivée</span>}
      </div>
    </section>
  )
}
