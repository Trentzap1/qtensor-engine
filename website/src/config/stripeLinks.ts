// Live Stripe Payment Links for QTensor self-serve compression tiers.
// All processing fees are baked into sticker prices (zero checkout surcharges).
// Each link redirects post-checkout to https://qtensor.com.au/intake?tier=<tier>.
export const STRIPE_PAYMENT_LINKS = {
  sponsoredPublicQuant: "https://buy.stripe.com/28E4gAcPJfNW69a1ef77O02",
  quantLoopAudit: "https://buy.stripe.com/5kQcN68zt31a69a3mn77O03",
  privateCompressionSprint: "https://buy.stripe.com/14AeVe3f9eJS9lm9KL77O04",
} as const;
