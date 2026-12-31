import { useState } from 'react'
import Welcome from './components/Welcome'

function App() {
  const [step, setStep] = useState(0)

  return (
    <main className="min-h-screen bg-surface font-sans text-ink">
      {step === 0 && <Welcome onStart={() => setStep(1)} />}
      {step === 1 && (
        <div className="p-8 text-center">
          <h2 className="text-2xl font-bold">Questionnaire Step (To be implemented)</h2>
          <button onClick={() => setStep(0)} className="mt-4 text-brand underline">Back</button>
        </div>
      )}
    </main>
  )
}

export default App
