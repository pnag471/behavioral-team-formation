'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'

interface Message {
  role: 'interviewer' | 'student'
  content: string
}

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// Pull FastAPI's `detail` out of an error response so the user sees the real cause.
async function errorDetail(res: Response): Promise<string> {
  try {
    const body = await res.json()
    return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body)
  } catch {
    return `${res.status} ${res.statusText}`
  }
}

// ---------------------------------------------------------------------------
// Voice layer (frontend only). The backend still receives plain text: the STT
// transcript is sent as `message` exactly as recognized, because that stored
// student turn is what span grounding quotes later.
//
// TODO(stt-engine): the browser Web Speech API is the demo path (Chrome/Edge;
// needs mic permission and a network connection, since Chrome recognizes speech
// server-side). Future cross-browser upgrade: record with MediaRecorder and
// transcribe server-side (Whisper / Gemini audio). Not built.
// TODO(tts-engine): browser speechSynthesis is the demo path. A cloud TTS would
// give a nicer voice for the recorded demo video but needs an API key. Not built.
// ---------------------------------------------------------------------------

// TODO(send-mode): clicking Stop sends the transcript. If recognition ends on its
// own (the student goes quiet), the transcript stays in the editable box so a
// misheard word can be fixed, then the student presses Send. Set this to true to
// auto-send whenever speech ends instead.
const AUTO_SEND_WHEN_SPEECH_ENDS = false

// Minimal typings: the Web Speech recognition API is not in TypeScript's DOM lib.
interface RecognitionResult { isFinal: boolean; 0: { transcript: string } }
interface RecognitionEvent { results: ArrayLike<RecognitionResult> }
interface Recognition {
  continuous: boolean
  interimResults: boolean
  lang: string
  onresult: ((e: RecognitionEvent) => void) | null
  onerror: ((e: { error: string }) => void) | null
  onend: (() => void) | null
  onspeechstart: (() => void) | null
  start(): void
  stop(): void
  abort(): void
}
type RecognitionCtor = new () => Recognition

function getRecognitionCtor(): RecognitionCtor | null {
  if (typeof window === 'undefined') return null
  const w = window as unknown as { SpeechRecognition?: RecognitionCtor; webkitSpeechRecognition?: RecognitionCtor }
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null
}

// Joins recognized segments with single spaces. Words are never changed.
const joinSegments = (parts: string[]) => parts.map((p) => p.trim()).filter(Boolean).join(' ')

export default function InterviewPage() {
  const router = useRouter()
  const [name, setName] = useState('')
  const [nameSubmitted, setNameSubmitted] = useState(false)
  // The server issues session_id in /conversation/start and keys the live chat by it, so we
  // must use that id (not a client-generated one). Persistence: a fresh session per page load.
  // Resuming after a reload would also need the message history and the server's in-memory
  // chat, which a reload loses, so storing only the id would not resume anything.
  const [sessionId, setSessionId] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [extracting, setExtracting] = useState(false)
  const [isComplete, setIsComplete] = useState(false)
  const [error, setError] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)

  // Voice state. voiceSupported is checked in the Start click handler (browser only).
  const [voiceSupported, setVoiceSupported] = useState(false)
  const [micBlocked, setMicBlocked] = useState(false)
  const [micError, setMicError] = useState('')
  const [listening, setListening] = useState(false)
  const [speaking, setSpeaking] = useState(false)
  // Browsers block audio until a user gesture; the "Tap to start" button sets this.
  const [audioUnlocked, setAudioUnlocked] = useState(false)
  const recognitionRef = useRef<Recognition | null>(null)
  const finalTranscriptRef = useRef('')
  const stopRequestedRef = useRef(false)
  const recognitionFailedRef = useRef(false)
  const sendRef = useRef<(text: string) => void>(() => {})

  // Stop the mic and any speech if the student leaves the page.
  useEffect(() => () => {
    recognitionRef.current?.abort()
    window.speechSynthesis?.cancel()
  }, [])

  const speak = (text: string) => {
    const synth = window.speechSynthesis
    if (!synth || !text) return
    synth.cancel()
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.lang = 'en-US'
    utterance.onstart = () => setSpeaking(true)
    utterance.onend = () => setSpeaking(false)
    utterance.onerror = () => setSpeaking(false)
    synth.speak(utterance)
  }

  // Barge-in: anything the student does to answer cuts the interviewer off.
  const stopSpeaking = () => {
    window.speechSynthesis?.cancel()
    setSpeaking(false)
  }

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const startInterview = async () => {
    if (!name.trim()) return
    setLoading(true)
    setError('')
    try {
      const res = await fetch(`${BASE_URL}/conversation/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ student_name: name }),
      })
      if (!res.ok) {
        setError(`Could not start the interview: ${await errorDetail(res)}`)
        return
      }
      const data = await res.json()
      setSessionId(data.session_id)
      setVoiceSupported(getRecognitionCtor() !== null)
      setMessages([{ role: 'interviewer', content: data.message }])
      setNameSubmitted(true)
    } catch {
      setError('Could not connect to the server. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  const sendText = async (text: string) => {
    if (!text.trim() || loading) return
    const studentMessage = text.trim()
    setInput('')
    stopSpeaking()

    const newMessages: Message[] = [
      ...messages,
      { role: 'student', content: studentMessage },
    ]
    setMessages(newMessages)
    setLoading(true)

    try {
      const res = await fetch(`${BASE_URL}/conversation/turn`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          student_name: name,
          message: studentMessage,
          history: newMessages,
        }),
      })
      if (!res.ok) {
        // Roll back so history never holds a student turn with no interviewer reply.
        setMessages(messages)
        setInput(studentMessage)
        setError(`Message not sent: ${await errorDetail(res)}`)
        return
      }
      setError('')
      const data = await res.json()
      // `message` is ConversationResponse.message; the same entry feeds the bubble and the history.
      const updated: Message[] = [
        ...newMessages,
        { role: 'interviewer', content: data.message },
      ]
      setMessages(updated)
      setIsComplete(data.is_complete)
      if (audioUnlocked) speak(data.message)
    } catch {
      setError('Something went wrong. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const sendMessage = () => sendText(input)

  // Recognition callbacks outlive the render that created them; keep the latest sendText.
  useEffect(() => {
    sendRef.current = sendText
  })

  const beginConversation = () => {
    setAudioUnlocked(true)
    const opening = messages[0]
    if (opening?.role === 'interviewer') speak(opening.content)
  }

  const startListening = () => {
    const Ctor = getRecognitionCtor()
    if (!Ctor || loading || listening) return
    stopSpeaking()
    setMicError('')
    const base = input.trim()   // anything already typed is kept, and speech is appended
    finalTranscriptRef.current = base
    stopRequestedRef.current = false
    recognitionFailedRef.current = false

    const rec = new Ctor()
    rec.continuous = true
    rec.interimResults = true
    rec.lang = 'en-US'
    rec.onspeechstart = stopSpeaking
    rec.onresult = (e) => {
      stopSpeaking()
      const finals: string[] = []
      const interim: string[] = []
      for (let i = 0; i < e.results.length; i++) {
        const r = e.results[i]
        ;(r.isFinal ? finals : interim).push(r[0].transcript)
      }
      finalTranscriptRef.current = joinSegments([base, ...finals])
      setInput(joinSegments([finalTranscriptRef.current, ...interim]))   // live interim view
    }
    rec.onerror = (e) => {
      if (e.error === 'no-speech' || e.error === 'aborted') return
      recognitionFailedRef.current = true
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        setMicBlocked(true)
        setMicError('Microphone access is blocked, so voice input is off. You can type your answers instead (or allow the mic in your browser settings and reload).')
      } else if (e.error === 'network') {
        setMicError('Voice input needs an internet connection. You can type your answer instead.')
      } else {
        setMicError(`Voice input stopped (${e.error}). You can type your answer instead.`)
      }
    }
    rec.onend = () => {
      recognitionRef.current = null
      setListening(false)
      // Only finalized speech is kept. Chrome finalizes pending words when stop() is called.
      const transcript = finalTranscriptRef.current
      setInput(transcript)
      const shouldSend = stopRequestedRef.current || AUTO_SEND_WHEN_SPEECH_ENDS
      if (shouldSend && !recognitionFailedRef.current && transcript) sendRef.current(transcript)
    }

    recognitionRef.current = rec
    try {
      rec.start()
      setListening(true)
    } catch {
      recognitionRef.current = null
      setMicError('Could not start voice input. You can type your answer instead.')
    }
  }

  const stopListening = () => {
    stopRequestedRef.current = true
    recognitionRef.current?.stop()
  }

  const voiceAvailable = voiceSupported && !micBlocked

  const extractProfile = async () => {
    setExtracting(true)
    setError('')
    try {
      const res = await fetch(`${BASE_URL}/conversation/extract?session_id=${sessionId}&student_name=${encodeURIComponent(name)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(messages),
      })
      if (!res.ok) {
        setError(`Failed to extract profile: ${await errorDetail(res)}`)
        return
      }
      const data = await res.json()
      router.push(`/profile/${data.student_id}`)
    } catch {
      setError('Failed to extract profile. Please try again.')
    } finally {
      setExtracting(false)
    }
  }

  if (!nameSubmitted) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center px-4">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-8 w-full max-w-md">
          <h1 className="text-2xl font-bold text-slate-800 mb-2">Behavioral Interview</h1>
          <p className="text-slate-500 text-sm mb-6">
            You'll have a short conversation about how you work in teams. There are no right or wrong answers.
          </p>
          <label className="block text-sm font-medium text-slate-700 mb-2">Your name</label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && startInterview()}
            placeholder="Enter your full name"
            className="w-full border border-slate-200 rounded-lg px-4 py-3 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-300 mb-4"
          />
          {error && <p className="text-red-500 text-xs mb-3">{error}</p>}
          <button
            onClick={startInterview}
            disabled={loading || !name.trim()}
            className="w-full py-3 bg-[#1e3a8a] text-white rounded-xl font-semibold text-sm hover:bg-blue-900 transition-colors disabled:opacity-40"
          >
            {loading ? 'Starting...' : 'Start Interview'}
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      {/* Header */}
      <div className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="font-bold text-slate-800">Behavioral Interview</h1>
          <p className="text-xs text-slate-400">Talking with {name}</p>
        </div>
        {isComplete && (
          <button
            onClick={extractProfile}
            disabled={extracting}
            className="px-4 py-2 bg-emerald-600 text-white rounded-lg text-sm font-semibold hover:bg-emerald-700 transition-colors disabled:opacity-40"
          >
            {extracting ? 'Building profile...' : 'Generate My Profile →'}
          </button>
        )}
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-6 max-w-3xl mx-auto w-full">
        {messages.map((msg, i) => (
          <div
            key={i}
            className={`mb-4 flex ${msg.role === 'student' ? 'justify-end' : 'justify-start'}`}
          >
            <div
              className={`max-w-[75%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                msg.role === 'student'
                  ? 'bg-[#1e3a8a] text-white rounded-br-sm'
                  : 'bg-white border border-slate-200 text-slate-700 rounded-bl-sm shadow-sm'
              }`}
            >
              {msg.content}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex justify-start mb-4">
            <div className="bg-white border border-slate-200 rounded-2xl rounded-bl-sm px-4 py-3 shadow-sm">
              <div className="flex gap-1 items-center h-4">
                <span className="w-2 h-2 bg-slate-300 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                <span className="w-2 h-2 bg-slate-300 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                <span className="w-2 h-2 bg-slate-300 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
              </div>
            </div>
          </div>
        )}

        {isComplete && !extracting && (
          <div className="text-center py-4">
            <p className="text-sm text-slate-500 mb-3">Interview complete! Ready to build your behavioral profile.</p>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Tap to start: the gesture browsers require before audio, then speaks the opening question */}
      {!isComplete && !audioUnlocked && (
        <div className="bg-white border-t border-slate-200 px-4 py-6">
          <div className="max-w-3xl mx-auto text-center">
            <button
              onClick={beginConversation}
              className="px-6 py-3 bg-[#1e3a8a] text-white rounded-xl font-semibold text-sm hover:bg-blue-900 transition-colors"
            >
              🔊 Tap to start
            </button>
            <p className="text-xs text-slate-400 mt-2">
              The interviewer will read each question aloud.
              {voiceSupported ? ' Answer by tapping the mic, or type.' : ' Type your answers below.'}
            </p>
          </div>
        </div>
      )}

      {/* Input */}
      {!isComplete && audioUnlocked && (
        <div className="bg-white border-t border-slate-200 px-4 py-4">
          <div className="max-w-3xl mx-auto">
            {/* Status: listening / speaking indicators */}
            <div className="h-5 mb-2 flex items-center gap-3 text-xs" aria-live="polite">
              {listening && (
                <span className="flex items-center gap-1.5 text-red-600 font-medium">
                  <span className="w-2 h-2 rounded-full bg-red-500 animate-pulse" />
                  Listening… tap Stop when you&apos;re done
                </span>
              )}
              {speaking && !listening && (
                <span className="flex items-center gap-2 text-blue-700 font-medium">
                  <span className="flex gap-0.5 items-end h-3">
                    <span className="w-0.5 h-1.5 bg-blue-600 animate-pulse" />
                    <span className="w-0.5 h-3 bg-blue-600 animate-pulse" style={{ animationDelay: '150ms' }} />
                    <span className="w-0.5 h-2 bg-blue-600 animate-pulse" style={{ animationDelay: '300ms' }} />
                  </span>
                  Interviewer speaking
                  <button onClick={stopSpeaking} className="underline text-blue-500 hover:text-blue-700 font-normal">
                    skip
                  </button>
                </span>
              )}
            </div>

            <div className="flex gap-3">
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey && !loading && !listening) {
                    e.preventDefault()
                    sendMessage()
                  }
                }}
                placeholder={voiceAvailable
                  ? 'Tap the mic and speak, or type your response… (Shift+Enter for new line)'
                  : 'Type your response... (Shift+Enter for new line)'}
                disabled={loading}
                readOnly={listening}
                rows={3}
                className={`flex-1 border rounded-xl px-4 py-3 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-300 disabled:opacity-40 resize-none ${
                  listening ? 'border-red-300 bg-red-50/40' : 'border-slate-200'
                }`}
              />
              <div className="flex flex-col gap-2">
                {voiceAvailable && (
                  <button
                    onClick={listening ? stopListening : startListening}
                    disabled={loading}
                    aria-pressed={listening}
                    aria-label={listening ? 'Stop and send' : 'Speak your answer'}
                    className={`px-5 py-2 rounded-xl font-semibold text-sm transition-colors disabled:opacity-40 ${
                      listening
                        ? 'bg-red-600 text-white hover:bg-red-700'
                        : 'bg-white border border-[#1e3a8a] text-[#1e3a8a] hover:bg-blue-50'
                    }`}
                  >
                    {listening ? '■ Stop' : '🎤 Speak'}
                  </button>
                )}
                <button
                  onClick={sendMessage}
                  disabled={loading || listening || !input.trim()}
                  className="px-5 py-2 bg-[#1e3a8a] text-white rounded-xl font-semibold text-sm hover:bg-blue-900 transition-colors disabled:opacity-40"
                >
                  Send
                </button>
              </div>
            </div>
            {!voiceSupported && (
              <p className="text-slate-400 text-xs text-center mt-2">
                Voice input isn&apos;t supported in this browser (try Chrome). Type your answers instead.
              </p>
            )}
            {micError && <p className="text-amber-600 text-xs text-center mt-2">{micError}</p>}
            {error && <p className="text-red-500 text-xs text-center mt-2">{error}</p>}
          </div>
        </div>
      )}
    </div>
  )
}