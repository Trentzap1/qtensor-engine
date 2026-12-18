# QTensor Website (`qtensor.com.au`)

Static **Astro 4 + Tailwind CSS** marketing and benchmark showcase for **QTensor**, Role-Constrained Fisher-MILP pure post-training quantization (PTQ) GGUF releases.

- **Live Site:** [qtensor.com.au](https://qtensor.com.au)
- **Public Releases:** [huggingface.co/Qtensor](https://huggingface.co/Qtensor)
- **Benchmark Dataset:** [huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks](https://huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks)
- **Parent R&amp;D Lab:** [ZeroFold](https://zerofold.com.au) (`Trent Parsons` · `ABN 67 960 245 395`)
- **Consulting & Custom Pilots:** `consult@qtensor.com.au`

---

## Site Structure

```text
website/
├── public/
│   ├── favicon.ico
│   ├── favicon.svg
│   └── robots.txt
├── src/
│   ├── env.d.ts
│   └── pages/
│       ├── index.astro       # Hero, Verified Deployment Matrix, Try-It Commands, Fisher-MILP Method, HF Repos & Pilot Form
│       ├── contact.astro     # Direct founder & ZeroFold contact channels + pilot modal
│       └── contacts.astro    # Redirect from /contacts -> /contact
├── astro.config.mjs
├── package.json
├── tailwind.config.mjs
└── tsconfig.json
```

---

## Local Development & Build

Run from the `website/` directory:

```bash
npm install
npm run dev
npm run build
npm run preview
```

---

## Deployment

Pushes to `main` touching `website/**` trigger `.github/workflows/deploy.yml`, which builds the static bundle (`npm ci && npm run build`) and deploys `./website/dist` to GitHub Pages.
