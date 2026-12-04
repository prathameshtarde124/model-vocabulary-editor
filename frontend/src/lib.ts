import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) { return twMerge(clsx(inputs)) }

export const number = (value: number, maximumFractionDigits = 0) =>
  new Intl.NumberFormat('en', { maximumFractionDigits }).format(value)

export const bytes = (value: number) => value >= 1048576
  ? `${number(value / 1048576, 2)} MiB`
  : `${number(value / 1024, 1)} KiB`

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message)
  }
}

export async function api<T>(path: string, method = 'GET', body?: object): Promise<T> {
  const form = body instanceof FormData
  const response = await fetch(`/api${path}`, {
    method,
    headers: body && !form ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? form ? body : JSON.stringify(body) : undefined,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const detail = payload?.detail
    const message = typeof detail === 'string' ? detail
      : Array.isArray(detail) ? detail.map((issue) => `${issue.loc.slice(1).join('.')}: ${issue.msg}`).join('; ')
      : `Request failed (HTTP ${response.status}).`
    throw new ApiError(message, response.status)
  }
  return response.json() as Promise<T>
}
