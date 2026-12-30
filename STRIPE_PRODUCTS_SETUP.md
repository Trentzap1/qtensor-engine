# Stripe Products & Payment Links Setup (`qtensor.com.au` v2 — AUD Ladder)

> **Action required before deploying `redesign-v2-light` to production:**
> Create the two new **AUD** one-time Products and Payment Links below in the Stripe Dashboard, then replace `TODO_STRIPE_LINK_TIER_1A` and `TODO_STRIPE_LINK_TIER_1B` inside `website/src/config/pricing.config.ts`.
>
> **Important:** Do **NOT** archive or delete the old USD Stripe products (`US$299` / `US$495` / `US$1,495`) until after the new site is live and verified.

---

## Tax / GST Reminder
- Confirm current Australian **GST registration status** for **Trent Ian Parsons trading as QTensor (ABN 67 960 245 395)** before enabling Stripe Tax or adding `"inc. GST"` / `"+ GST"` labels on invoices or checkout pages.

---

## Product 1 — Tier 1A: Quant Shootout Audit
- **Product Name:** `QTensor — Tier 1A: Quant Shootout Audit`
- **Description:** `Compare up to 3 existing GGUFs on 50–100 of your own prompts (0% overlap), filled-context VRAM & speed receipts, failure-mode breakdown, and signed .qcert evaluation memo (~2 business days).`
- **Pricing:** One-time · **`A$1,500.00 AUD`**
- **Payment Link Success URL:** `https://qtensor.com.au/thanks?tier=1a`
- **Payment Link Cancel / Back URL:** `https://qtensor.com.au/#pricing`
- **Config key to update:** `PRICING_CONFIG.tier1a.checkoutUrl` — **WIRED:** `https://buy.stripe.com/9B614ocPJ1X6btuf5577O05` (`prod_Vu6WvCY15DVF3b` / `price_1UsIJbIHiLU7UlHZX2s59sDg` / `plink_1UsIJcIHiLU7UlHZtKhVctA9`)

---

## Product 2 — Tier 1B: Custom Compile & `.qcert` Sprint
- **Product Name:** `QTensor — Tier 1B: Custom Compile & .qcert Sprint`
- **Description:** `Raw BF16 weights compiled via qtensor-compiler v0.1.1 for your exact GPU VRAM envelope, head-to-head shootout vs. Q4_K_M (50–150 prompts), runtime flags, signed Ed25519 .qcert, and honest pass/fail report (~3–5 business days).`
- **Pricing:** One-time · **`A$2,900.00 AUD`**
- **Payment Link Success URL:** `https://qtensor.com.au/thanks?tier=1b`
- **Payment Link Cancel / Back URL:** `https://qtensor.com.au/#pricing`
- **Config key to update:** `PRICING_CONFIG.tier1b.checkoutUrl` — **WIRED:** `https://buy.stripe.com/aFa7sMg1VbxG8hi9KL77O06` (`prod_Vu6WcUw6Vgktju` / `price_1UsIJcIHiLU7UlHZ3QOTxEFr` / `plink_1UsIJdIHiLU7UlHZGasjdyju`)

---

## Post-Setup Verification Checklist
1. Paste both live `https://buy.stripe.com/...` URLs into `website/src/config/pricing.config.ts`.
2. Run `npm.cmd run build` inside `website/` and confirm `0` errors.
3. Click both checkout buttons in preview to verify AUD pricing and `/thanks?tier=1a` / `/thanks?tier=1b` redirect targets.
