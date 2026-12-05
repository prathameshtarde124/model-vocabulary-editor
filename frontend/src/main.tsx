import { createRoot } from 'react-dom/client'
import { App } from './app'
import '@fontsource-variable/space-grotesk'
import '@fontsource/instrument-serif/latin-400.css'
import '@fontsource/instrument-serif/latin-400-italic.css'
import './style.css'

createRoot(document.getElementById('root')!).render(<App />)
