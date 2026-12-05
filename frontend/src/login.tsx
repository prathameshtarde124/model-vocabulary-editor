import { ArrowUpRight } from 'lucide-react'
import { BrandLink, LogoGuide, productName } from './components/brand'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { Field, InlineError } from './components/shared'
import type { AuthStatus } from './types'

const signInMessages: Record<string, string> = {
  cancelled: 'Google sign-in was cancelled. Try again when you’re ready.',
  denied: 'This Google account does not have access to the workspace.',
  expired: 'This sign-in attempt expired. Start a new one.',
  failed: 'Google sign-in could not be completed. Try again.',
  unavailable: 'Google sign-in is not configured for this deployment.',
}

function GoogleMark() {
  return <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">
    <path fill="#ea4335" d="M24 9.5c3.5 0 6.6 1.2 9 3.5l6.7-6.7C35.7 2.4 30.3 0 24 0 14.6 0 6.4 5.4 2.5 13.3l7.9 6.1C12.2 13.7 17.6 9.5 24 9.5z" />
    <path fill="#4285f4" d="M47.5 24.5c0-1.6-.2-3.1-.4-4.5H24v9h13.2c-.6 3-2.3 5.5-4.9 7.2l7.7 6c4.5-4.2 7.5-10.4 7.5-17.7z" />
    <path fill="#fbbc05" d="M10.4 28.6c-.5-1.5-.8-3-.8-4.6s.3-3.1.8-4.6l-7.9-6.1C.9 16.5 0 20.2 0 24s.9 7.5 2.5 10.7z" />
    <path fill="#34a853" d="M24 48c6.5 0 12-2.1 16-5.8l-7.7-6c-2.2 1.5-5 2.3-8.3 2.3-6.4 0-11.8-4.2-13.6-9.9l-7.9 6.1C6.4 42.6 14.6 48 24 48z" />
  </svg>
}

export function LoginPage({ auth, error, retry }: {
  auth: AuthStatus | null
  error: string
  retry: () => void
}) {
  const reason = new URLSearchParams(window.location.search).get('signin')
  const message = error || (reason && Object.hasOwn(signInMessages, reason) ? signInMessages[reason] : '')

  return <main className="login-page">
    <div className="login-header"><BrandLink /></div>
    <div className="login-layout">
      <div className="login-preview">
        <div className="login-preview-content">
          <p>A workshop for <em>model vocabulary.</em></p>
          <LogoGuide />
        </div>
      </div>
      <section className="login-panel" aria-labelledby="login-title">
        <h1 id="login-title">Sign in</h1>
        <p>Open {productName} with your Google account.</p>
        {message && <InlineError>{message}</InlineError>}
        {auth?.user ? <div className="login-actions">
          <span className="muted">Signed in as {auth.user.email}</span>
          <Button asChild><a href="/">Open workspace</a></Button>
        </div> : auth ? <>
          <form className="login-form" action="/api/auth/google" method="get"
            aria-describedby={auth.configured ? undefined : 'login-availability'}>
            <Field label="Email (optional)">
              <Input name="email" type="email" autoComplete="email" placeholder="you@example.com" maxLength={254} disabled={!auth.configured} />
            </Field>
            <Button variant="secondary" className="google-button" disabled={!auth.configured}><GoogleMark /> Continue with Google</Button>
          </form>
          {!auth.configured && <p className="login-note" id="login-availability">Google sign-in is not configured for this deployment.</p>}
          {!auth.required && <a className="login-back" href="/">Open demo workspace <ArrowUpRight size={15} aria-hidden="true" /></a>}
        </> : <div className="login-actions">
          {error ? <Button variant="secondary" onClick={retry}>Retry connection</Button> : <span role="status" className="muted">Checking sign-in availability…</span>}
        </div>}
      </section>
    </div>
  </main>
}
