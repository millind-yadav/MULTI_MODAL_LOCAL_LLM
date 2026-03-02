/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        void:    '#080808',
        surface: '#0d0d0d',        // kept dark but dot grid adds texture
        panel:   '#111111',
        card:    '#1a1a1a',
        border:  '#2a2010',
        accent: {
          DEFAULT: '#f59e0b',
          hover:   '#fbbf24',
          dim:     '#92400e',
        },
        txtprimary:   '#fef3c7',
        txtsecondary: '#fde68a',
        txtmuted:     '#d97706',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        'accent-glow':    '0 0 12px 2px rgba(245,158,11,0.35)',
        'accent-glow-lg': '0 0 24px 6px rgba(245,158,11,0.25)',
        'purple-glow':    '0 0 16px 3px rgba(146,64,14,0.4)',
        'card':           '0 4px 24px rgba(0,0,0,0.6)',
        'card-hover':     '0 8px 32px rgba(0,0,0,0.7)',
        'inset-border':   'inset 0 0 0 1px rgba(245,158,11,0.25)',
      },
      backgroundImage: {
        'gradient-sidebar': 'linear-gradient(180deg, #1a1200 0%, #111111 100%)',
        'gradient-accent':  'linear-gradient(135deg, #92400e, #f59e0b)',
        'gradient-user':    'linear-gradient(135deg, #78350f, #b45309)',
        // ← more visible amber dots so the grid actually shows up
        'dot-grid':         'radial-gradient(circle, rgba(245,158,11,0.15) 1px, transparent 1px)',
      },
      backgroundSize: {
        'dot-grid': '24px 24px',
      },
      keyframes: {
        'fade-in-up': {
          '0%':   { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        'fade-in': {
          '0%':   { opacity: '0' },
          '100%': { opacity: '1' },
        },
        'pulse-dot': {
          '0%, 100%': { opacity: '0.3', transform: 'scale(0.85)' },
          '50%':      { opacity: '1',   transform: 'scale(1)' },
        },
        'glow-pulse': {
          '0%, 100%': { boxShadow: '0 0 8px 1px rgba(245,158,11,0.2)' },
          '50%':      { boxShadow: '0 0 20px 4px rgba(245,158,11,0.5)' },
        },
        'shimmer': {
          '0%':   { backgroundPosition: '-200% center' },
          '100%': { backgroundPosition: '200% center' },
        },
        'spin-slow': {
          '0%':   { transform: 'rotate(0deg)' },
          '100%': { transform: 'rotate(360deg)' },
        },
      },
      animation: {
        'fade-in-up':  'fade-in-up 0.25s ease-out forwards',
        'fade-in':     'fade-in 0.2s ease-out forwards',
        'pulse-dot':   'pulse-dot 1.4s ease-in-out infinite',
        'glow-pulse':  'glow-pulse 2s ease-in-out infinite',
        'spin-slow':   'spin-slow 2s linear infinite',
      },
    },
  },
  plugins: [require('@tailwindcss/typography')],
};