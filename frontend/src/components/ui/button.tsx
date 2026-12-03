import { Slot } from '@radix-ui/react-slot'
import type { ComponentProps } from 'react'
import { cn } from '../../lib'

export function Button({ className, variant = 'primary', asChild, ...props }: ComponentProps<'button'> & {
  variant?: 'primary' | 'secondary' | 'ghost'
  asChild?: boolean
}) {
  const Component = asChild ? Slot : 'button'
  return <Component className={cn('button', `button-${variant}`, className)} {...props} />
}
