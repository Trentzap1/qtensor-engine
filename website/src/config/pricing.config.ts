// Centralized AUD pricing & Stripe Payment Link configuration for qtensor.com.au.
// Replace TODO_STRIPE_LINK_* placeholders with real live Payment Links after creating
// the new AUD products documented in STRIPE_PRODUCTS_SETUP.md.

export const PRICING_CONFIG = {
  currency: 'AUD',
  tier1a: {
    id: '1a',
    label: 'Tier 1A · Quant Shootout Audit',
    priceDisplay: 'A$1,500',
    turnaround: '~2 business days',
    checkoutUrl: 'https://buy.stripe.com/9B614ocPJ1X6btuf5577O05',
    scopeUrl: '/contact/?tier=1a',
    ctaLabel: 'Buy Audit — A$1,500',
  },
  tier1b: {
    id: '1b',
    label: 'Tier 1B · Custom Compile & .qcert Sprint',
    priceDisplay: 'A$2,900',
    turnaround: '~3–5 business days',
    checkoutUrl: 'https://buy.stripe.com/aFa7sMg1VbxG8hi9KL77O06',
    scopeUrl: '/contact/?tier=1b',
    ctaLabel: 'Start Sprint — A$2,900',
  },
  pilot: {
    id: 'pilot',
    label: 'Sovereign Air-Gapped Pilot',
    priceDisplay: 'From A$7,500',
    turnaround: '2 weeks',
    scopeUrl: '/contact/?tier=pilot',
    ctaLabel: 'Request Scope →',
  },
} as const;
