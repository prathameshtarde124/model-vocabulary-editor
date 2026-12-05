import { createRoot } from 'react-dom/client'
import { App } from './app'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/newsreader/wght.css'
import '@fontsource-variable/newsreader/wght-italic.css'
import './style.css'

createRoot(document.getElementById('root')!).render(<App />)
