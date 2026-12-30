import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

afterEach(() => cleanup())
// jsdom has no scrollTo on elements
Element.prototype.scrollTo = function () {} as typeof Element.prototype.scrollTo

// jsdom cannot draw: the space header's canvas just stays blank in tests (instead of a warning per render)
HTMLCanvasElement.prototype.getContext = (() => null) as typeof HTMLCanvasElement.prototype.getContext
