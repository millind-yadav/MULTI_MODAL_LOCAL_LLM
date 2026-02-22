/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        void:    '#09081a',
        surface: '#110f26',
        panel:   '#160f2e',
        card:    '#1c1838',
        border:  '#2a2550',
        accent: {
          DEFAULT: '#22d3ee',
          hover:   '#67e8f9',
          dim:     '#0891b2',
        },
        txtprimary:   '#e4e1f5',
        txtsecondary: '#9b97c0',
        txtmuted:     '#5c587a',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        'accent-glow':  '0 0 12px 2px rgba(34,211,238,0.35)',
        'accent-glow-lg': '0 0 24px 6px rgba(34,211,238,0.25)',
        'purple-glow':  '0 0 16px 3px rgba(139,92,246,0.4)',
        'card':         '0 4px 24px rgba(0,0,0,0.5)',
        'card-hover':   '0 8px 32px rgba(0,0,0,0.6)',
        'inset-border': 'inset 0 0 0 1px rgba(34,211,238,0.25)',
      },
      backgroundImage: {
        'gradient-sidebar': 'linear-gradient(180deg, #1a1340 0%, #160f2e 100%)',
        'gradient-accent':  'linear-gradient(135deg, #0891b2, #22d3ee)',
        'gradient-user':    'linear-gradient(135deg, #5b21b6, #7c3aed)',
        'dot-grid':         'radial-gradient(circle, rgba(42,37,80,0.7) 1px, transparent 1px)',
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
          '0%, 100%': { boxShadow: '0 0 8px 1px rgba(34,211,238,0.2)' },
          '50%':      { boxShadow: '0 0 20px 4px rgba(34,211,238,0.5)' },
        },
        'shimmer': {
          '0%':   { backgroundPosition: '-200% center' },
          '100%': { backgroundPosition: '200% center' },
        },
      },
      animation: {
        'fade-in-up':  'fade-in-up 0.25s ease-out forwards',
        'fade-in':     'fade-in 0.2s ease-out forwards',
        'pulse-dot':   'pulse-dot 1.4s ease-in-out infinite',
        'glow-pulse':  'glow-pulse 2s ease-in-out infinite',
      },
    },
  },
  plugins: [require('@tailwindcss/typography')],
};
