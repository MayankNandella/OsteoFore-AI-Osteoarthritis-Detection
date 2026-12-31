import React from 'react';

export default function Welcome({ onStart }) {
  return (
    <section className="relative overflow-hidden bg-gradient-to-br from-card to-brand-wash p-6 min-h-screen flex flex-col justify-center max-w-3xl mx-auto shadow-md rounded-[16px] m-4">
      {/* Decorative Blob */}
      <div className="absolute top-4 right-4 w-16 h-16 md:w-24 md:h-24 text-brand opacity-40" aria-hidden="true">
        <svg viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="60" cy="60" r="52" stroke="currentColor" strokeWidth="1.5" opacity=".25"/>
          <path d="M38 72c8-18 22-28 22-28s14 10 22 28" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"/>
          <circle cx="60" cy="44" r="10" stroke="currentColor" strokeWidth="2"/>
          <path d="M24 88h72" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" opacity=".4"/>
        </svg>
      </div>

      <div className="relative z-10 flex flex-col gap-6">
        <div>
          <span className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-brand bg-brand-wash border border-brand/20 px-3 py-1.5 rounded-[12px] mb-3">
            <span className="w-1.5 h-1.5 rounded-[2px] bg-brand shadow-[0_0_0_3px_rgba(15,92,85,0.25)]"></span>
            Community health screening
          </span>
          <h2 className="text-4xl md:text-5xl font-bold leading-tight tracking-tight text-ink">
            Early screening for joint health
          </h2>
          <p className="mt-4 text-lg text-ink-soft max-w-prose leading-relaxed">
            This tool helps healthcare workers record a patient's symptoms and combine them with gait, wearable-sensor, or X-ray data to generate a preliminary osteoarthritis (OA) risk score. It does not replace a doctor's diagnosis.
          </p>
        </div>

        {/* About OA */}
        <div className="bg-surface/30 border border-brand/15 rounded-[14px] p-5 shadow-sm">
          <div className="flex items-center gap-3 mb-3">
            <div className="w-8 h-8 text-brand bg-brand-wash rounded-[6px] flex items-center justify-center p-1.5">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"></path></svg>
            </div>
            <h3 className="text-xl font-semibold text-ink m-0">Understanding Osteoarthritis (OA)</h3>
          </div>
          <p className="text-base text-ink-soft mb-4">
            Osteoarthritis is a degenerative joint disease where the cartilage protecting bone ends wears down. It primarily affects knees, hips, and hands, causing stiffness and reducing mobility.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 bg-surface-2 p-3 rounded-[10px]">
            <div className="flex flex-col gap-1">
              <span className="text-xl font-bold text-brand leading-none">45+</span>
              <span className="text-xs font-medium text-ink-mute uppercase tracking-wide">Most affected age</span>
            </div>
            <div className="flex flex-col gap-1">
              <span className="text-xl font-bold text-brand leading-none">22-39%</span>
              <span className="text-xs font-medium text-ink-mute uppercase tracking-wide">Prevalence in rural India</span>
            </div>
            <div className="flex flex-col gap-1">
              <span className="text-xl font-bold text-brand leading-none">2.5x</span>
              <span className="text-xs font-medium text-ink-mute uppercase tracking-wide">Higher risk in Women</span>
            </div>
          </div>
        </div>

        {/* Feature Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 my-2">
          {[
            { title: "WOMAC questionnaire", desc: "10-item pain and mobility assessment.", icon: <><path d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2"/><rect x="9" y="3" width="6" height="4" rx="1"/><path d="M9 12h6M9 16h4"/></> },
            { title: "Sensor integration", desc: "Import gait and ROM scores.", icon: <><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/><circle cx="12" cy="12" r="3"/></> },
            { title: "X-ray analysis", desc: "Optional AI-assisted grading.", icon: <><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/></> },
            { title: "Offline-first", desc: "Works without connectivity.", icon: <path d="M12 22s8-4 8-10V5.5l-8-3-8 3V12c0 6 8 10 8 10z"/> }
          ].map((f, i) => (
            <article key={i} className="bg-surface/50 border border-hairline p-4 rounded-[14px] flex flex-col items-start shadow-sm transition hover:-translate-y-1 hover:shadow-md hover:border-brand/30">
              <div className="w-8 h-8 rounded-[6px] bg-brand-wash text-brand flex items-center justify-center mb-3">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="w-5 h-5">{f.icon}</svg>
              </div>
              <h3 className="text-base font-semibold text-ink">{f.title}</h3>
              <p className="text-sm text-ink-mute mt-1">{f.desc}</p>
            </article>
          ))}
        </div>

        {/* Stats strip */}
        <div className="flex gap-4 p-3 bg-surface border border-hairline rounded-[12px] flex-wrap justify-between md:justify-start md:gap-8">
          <div className="flex items-baseline gap-2"><strong className="text-xl font-bold text-ink">5</strong><span className="text-sm text-ink-mute font-medium">Languages</span></div>
          <div className="flex items-baseline gap-2"><strong className="text-xl font-bold text-ink">6</strong><span className="text-sm text-ink-mute font-medium">Steps</span></div>
          <div className="flex items-baseline gap-2"><strong className="text-xl font-bold text-ink">NE</strong><span className="text-sm text-ink-mute font-medium">Northeast India</span></div>
        </div>

        {/* Form Block */}
        <div className="flex flex-col gap-4 bg-surface p-5 border border-hairline rounded-[14px]">
          <div className="flex flex-col gap-2">
            <label htmlFor="workerName" className="text-sm font-semibold text-ink">Healthcare worker / facility name</label>
            <input type="text" id="workerName" className="px-4 py-3 bg-card border border-hairline rounded-[10px] focus:outline-none focus:border-brand focus:ring-1 focus:ring-brand shadow-sm text-ink" placeholder="Community Health Camp, Ukhrul" />
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="flex flex-col gap-2">
              <label htmlFor="patientId" className="text-sm font-semibold text-ink">Patient ID</label>
              <input type="text" id="patientId" className="px-4 py-3 bg-card border border-hairline rounded-[10px] focus:outline-none focus:border-brand focus:ring-1 focus:ring-brand shadow-sm text-ink" placeholder="NER-2026-0143" />
            </div>
            <div className="flex flex-col gap-2">
              <label htmlFor="screenDate" className="text-sm font-semibold text-ink">Screening date</label>
              <input type="text" id="screenDate" className="px-4 py-3 bg-card border border-hairline rounded-[10px] focus:outline-none focus:border-brand focus:ring-1 focus:ring-brand shadow-sm text-ink" placeholder="dd/mm/yyyy" />
            </div>
          </div>
        </div>
      </div>

      {/* Actions */}
      <div className="mt-8 flex justify-end">
        <button 
          onClick={onStart}
          className="group inline-flex items-center gap-2 bg-brand hover:bg-brand-hover text-white px-6 py-3 rounded-[12px] font-semibold text-lg transition-colors shadow-sm cursor-pointer"
        >
          Start screening
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="w-5 h-5 transition-transform group-hover:translate-x-1"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
        </button>
      </div>
    </section>
  );
}
