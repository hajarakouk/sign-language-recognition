import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import CameraPreview from './CameraPreview.jsx'
import './styles.css'

const api = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
const languages = { en: 'Anglais', fr: 'Français', ar: 'Arabe' }
const healthLabels = {
  checking: 'Vérification de l’API…',
  ready: 'API connectée',
  offline: 'API inaccessible',
}
const maxBytes = 12 * 1024 * 1024

function App() {
  const [health, setHealth] = useState('checking')
  const [check, setCheck] = useState(0)
  const [language, setLanguage] = useState('en')
  const [recording, setRecording] = useState(false)
  const [pending, setPending] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')
  const [speechError, setSpeechError] = useState('')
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

  useEffect(() => {
    window.speechSynthesis?.getVoices()
    return () => {
      request.current?.abort()
      window.speechSynthesis?.cancel()
    }
  }, [])

  async function recognizeVideo(video) {
    if (request.current) return
    setPrediction(null)
    setError('')
    setSpeechError('')
    window.speechSynthesis?.cancel()
    if (!video.size || video.size > maxBytes) {
      setError('Choisis une vidéo non vide de 12 Mo maximum.')
      return
    }

    const controller = new AbortController()
    request.current = controller
    setPending(true)
    const form = new FormData()
    form.append('video', video)
    form.append('output_language', language)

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
        setError(typeof result.detail === 'string' ? result.detail : 'La vidéo n’a pas pu être analysée.')
      }
    } catch {
      if (!controller.signal.aborted) setError('L’analyse a échoué. Vérifie la connexion à l’API et réessaie.')
    } finally {
      request.current = null
      if (!controller.signal.aborted) {
        setPending(false)
        resultArea.current?.focus()
      }
    }
  }

  function speak() {
    setSpeechError('')
    const speech = window.speechSynthesis
    const locale = prediction.output_language
    const voice = speech?.getVoices().find((entry) =>
      entry.localService && entry.lang.toLowerCase().split(/[-_]/)[0] === locale
    )
    if (!voice) {
      setSpeechError('Aucune voix locale pour cette langue. Le texte reste disponible.')
      return
    }
    speech.cancel()
    const utterance = new SpeechSynthesisUtterance(prediction.text)
    utterance.voice = voice
    utterance.lang = voice.lang
    utterance.onerror = (event) => {
      if (!['canceled', 'interrupted'].includes(event.error)) setSpeechError('La lecture audio a échoué.')
    }
    speech.speak(utterance)
  }

  return (
    <main className="shell">
      <header className="bar">
        <span className="brand">SignAI<span>.</span></span>
        <div className="connection">
          <span className="status" data-state={health} role="status">{healthLabels[health]}</span>
          <button className="secondary" type="button" disabled={health === 'checking'} onClick={() => {
            setHealth('checking')
            setCheck(check + 1)
          }}>Vérifier</button>
        </div>
      </header>
      <section className="workbench" aria-labelledby="title">
        <div className="intro">
          <h1 id="title">Reconnaissance ASL</h1>
          <p>Enregistre un signe avec la caméra ou sélectionne une courte vidéo.</p>
        </div>
        <div className="controls">
          <fieldset disabled={pending || recording}>
            <legend>Langue du résultat</legend>
            <div className="choices">
              {Object.entries(languages).map(([code, name]) => (
                <label key={code}>
                  <input type="radio" name="language" value={code} checked={language === code}
                    onChange={() => setLanguage(code)} />
                  {name}
                </label>
              ))}
            </div>
          </fieldset>
          <label className="upload">
            Choisir une vidéo
            <input type="file" accept=".mp4,.webm,.mov,.avi,.mkv" disabled={pending || recording}
              onChange={(event) => {
                const video = event.target.files[0]
                if (video) recognizeVideo(video)
                event.target.value = ''
              }} />
          </label>
          <div className="result" ref={resultArea} tabIndex={-1} aria-label="Résultat de la reconnaissance">
            <div role="status">
              {pending && <p>Analyse du signe en cours…</p>}
              {prediction && <>
                <p className="sample" lang={prediction.output_language} dir={prediction.output_language === 'ar' ? 'rtl' : 'ltr'}>
                  {prediction.text}
                </p>
                {prediction.distance !== null && <p>Distance DTW {prediction.distance.toFixed(3)}</p>}
              </>}
            </div>
            {prediction?.label && prediction.label !== 'unknown' && (
              <button className="secondary" type="button" onClick={speak}>Écouter</button>
            )}
            {error && <p className="error" role="alert">{error}</p>}
            {speechError && <p className="error" role="alert">{speechError}</p>}
          </div>
        </div>
      </section>
      <CameraPreview onClip={recognizeVideo} busy={pending}
        recording={recording} setRecording={setRecording} />
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
