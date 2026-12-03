import type { ComponentProps } from 'react'
import { cn } from '../../lib'

export function Input({ className, ...props }: ComponentProps<'input'>) {
  return <input className={cn('input', className)} {...props} />
}
