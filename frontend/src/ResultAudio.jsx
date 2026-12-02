import React, { useEffect, useRef, useState } from 'react'

const playbackLabels = { idle: 'Play audio', playing: 'Pause audio', paused: 'Resume audio' }
const clips = import.meta.glob('./audio/*.mp3', { eager: true, query: '?url', import: 'default' })

export default function ResultAudio({ label }) {
  const audio = useRef(null)
  const source = clips['./audio/' + label + '.mp3']
  const [state, setState] = useState('idle')
  const [error, setError] = useState('')

  useEffect(() => {
    const player = audio.current
    return () => player?.pause()
  }, [])

  async function togglePlayback() {
    const player = audio.current
    if (!player) return
    setError('')

    if (!player.paused) {
      player.pause()
      return
    }
    try {
      await player.play()
    } catch (cause) {
      if (cause.name !== 'AbortError') setError('Could not play the audio. Try again.')
    }
  }

  return (
    <footer className="result-audio">
      <div className="audio-strip">
        <div>
          <p className="audio-title">Spoken result {source && <span className="audio-credit">by ElevenLabs</span>}</p>
          <p className="audio-status" role="status">
            {state === 'playing' ? 'Playing' : state === 'paused' ? 'Paused' : source ? 'Ready to play' : 'Waiting for a recognized sign'}
          </p>
        </div>
        <button className="audio-toggle" type="button" disabled={!source} aria-label={playbackLabels[state]}
          title={playbackLabels[state]} onClick={togglePlayback}>
          <span className={state === 'playing' ? 'pause-icon' : 'play-icon'} aria-hidden="true" />
        </button>
      </div>
      {source && <audio ref={audio} src={source} preload="none" hidden
        onPlay={() => setState('playing')}
        onPause={(event) => setState(event.currentTarget.ended ? 'idle' : 'paused')}
        onEnded={() => setState('idle')}
        onError={() => {
          setState('idle')
          setError('Could not load the audio.')
        }} />}
      {error && <p className="error" role="alert">{error}</p>}
    </footer>
  )
}
