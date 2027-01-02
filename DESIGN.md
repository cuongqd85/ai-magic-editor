# DESIGN.md — AI Magic Studio v3.0

> Design system specification for **AI Magic Studio** (FastAPI + React/Vite/Tailwind Web UI), authored in a minimalist **Creative AI Studio** aesthetic with adaptive Light/Dark mode support and Modern Web Guidance accessibility compliance.

---

## 1. Visual Direction & Aesthetic Philosophy

- **Theme:** Creative AI Studio — calm, tactile, precision-first workspace where neutral architectural chrome recedes so the user's document or artwork remains the focal point.
- **Core Principles:**
  1. **Canvas-First Hierarchy:** The central document stage occupies the largest visual area (`1fr`), framed by a slim mode rail, a compact top command bar (`52px`), and a contextual right inspector (`380px`).
  2. **Zero Visual Clutter:** Controls appear only for the active studio mode. Numerical coordinates, pixel sizes, and color hex codes use `tabular-nums` monospace alignment.
  3. **Seamless Light & Dark Modes:** Supports automatic OS theme (`color-scheme: light dark`) plus an explicit studio theme toggle (`Auto` / `Light` / `Dark`) without flash of unthemed content.
  4. **Accessible & Tactile:** Minimum 4.5:1 text contrast, 3:1 UI boundary contrast (WCAG 1.4.11), non-color status indicators (icons + labels), and native `<dialog closedby="any">` modals.

---

## 2. Color Tokens

### 2.1 Surface & Ink Palette

| Token | Light Studio | Dark Studio | Usage |
| :--- | :--- | :--- | :--- |
| `--bg-desk` | `#F1F5F9` | `#090D16` | Central canvas backdrop & studio mat |
| `--bg-surface` | `#FFFFFF` | `#111827` | Header bar, tool rail, inspector panels |
| `--bg-elevated` | `#F8FAFC` | `#1B2436` | Cards, nested drawers, input backgrounds |
| `--bg-hover` | `#EEF2F7` | `#243047` | Hover states on interactive rows/buttons |
| `--text-primary` | `#0F172A` | `#F8FAFC` | Headings, primary labels, active controls |
| `--text-secondary` | `#475569` | `#94A3B8` | Hints, metadata, inactive tab labels |
| `--border-subtle` | `#CBD5E1` | `#334155` | Panel dividers, input outlines (>= 3:1 contrast) |
| `--border-strong` | `#94A3B8` | `#475569` | Focused inputs, active card outlines |

### 2.2 Brand & Semantic Accents

| Token | Light | Dark | Usage |
| :--- | :--- | :--- | :--- |
| `--accent-primary` | `#6D28D9` | `#8B5CF6` | Primary CTAs, active mode highlight, text box handles |
| `--accent-primary-ink` | `#FFFFFF` | `#0B0F17` | Text/icons inside primary accent buttons |
| `--accent-secondary` | `#0284C7` | `#38BDF8` | Overlay placement guides, PDF native badges |
| `--status-ok` | `#15803D` | `#4ADE80` | Connected AI provider / applied edit confirmation |
| `--status-warn` | `#B45309` | `#FBBF24` | Missing optional keys / fallback triggered |
| `--status-danger` | `#DC2626` | `#F87171` | Inpaint mask stroke, destructive delete actions |

### 2.3 Canvas Studio Mat Pattern

- Subtle radial dot matrix (`20px x 20px`) over `--bg-desk` to visually ground white or transparent documents without competing with fine document lines.
- Checkerboard pattern (`12px` tiles) reserved strictly for transparent PNG/cutout previews.

---

## 3. Typography & Scale

- **UI Sans Stack:** `'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif`
- **Technical Mono Stack:** `'JetBrains Mono', 'Cascadia Code', ui-monospace, monospace`

| Role | Size / Line-Height | Weight | Notes |
| :--- | :--- | :--- | :--- |
| Studio Brand (`h1`) | `15px / 20px` | `700` | Single `<h1>` in header, tight tracking `-0.01em` |
| Panel Section (`h2`) | `13px / 18px` | `600` | Uppercase micro-label or clean card title |
| Body / Control Label | `13px / 18px` | `500` | Compact studio density |
| Micro Meta / Badge | `11px / 16px` | `600` | `font-variant-numeric: tabular-nums` |

---

## 4. Layout & Spatial Grid

```text
+-----------------------------------------------------------------------+
| TOP BAR (52px): Brand | Doc Badge & Undo/Redo | AI Engine | Theme/API |
+---------+---------------------------------------------+---------------+
| RAIL    | CENTRAL CANVAS STAGE (1fr)                  | INSPECTOR     |
| (68px)  |                                             | (380px)       |
|         |  [Floating Top Pill: Zoom / Focus / Split]  |               |
| - AI    |                                             | Mode-specific |
| - Text  |       Document / Interactive Canvas         | tools, AI bar |
| - Erase |       (Centered, Smooth Zoom & Pan)         | & parameters  |
| - Stamp |                                             |               |
| - Tools |  [Bottom Bar: Page Nav / Coordinates]       | [Primary CTA] |
+---------+---------------------------------------------+---------------+
```

- **Viewport Lock:** `block-size: 100dvh`, `inline-size: 100%` (never `100vw`).
- **Scroll Containment:** Each side panel uses `overflow-y: auto; scrollbar-gutter: stable; overscroll-behavior: contain;` so scrolling the inspector never shifts layout or drags the canvas.
- **Flex/Grid Safety:** All main grid/flex children carry `min-width: 0; min-height: 0;` to prevent long filenames or prompts from breaking the 3-column studio grid.
- **Responsive Breakpoint (`< 1024px`):** Rail collapses into a horizontal compact bar and Inspector stacks cleanly below the Canvas stage.

---

## 5. Core Component Specifications

1. **Mode Rail Buttons:** `44px x 44px` minimum hit target, crisp 1.5px stroke icon + short label (`AI`, `Chữ`, `Xóa`, `Ghép`, `Pro`), active state marked with left accent pill + tinted background + bold label (never color alone).
2. **Interactive Document Canvas:**
   - Renders active document image crisply (`image-rendering: high-quality` / crisp pixels at high zoom).
   - Supports mode-specific vector/raster overlays:
     - **AI Command:** Optional green ROI selection box, numbered `#1..#N` bounding overlays, interactive drag-to-split Before/After divider.
     - **Batch Text:** Multi-rect drawing, click-to-select & drag/resize handles for each box, synced bidirectionally with the right inspector cards.
     - **Inpaint:** Smooth brush/rect/polygon mask canvas exporting exact RGBA alpha mask aligned to document pixels.
     - **Composite:** Live drag-to-position & scale preview for stamps/signatures/logos with checkerboard cutout thumbnail.
     - **Pro Tools:** Crosshair eyedropper cursor + rect/line/arrow drawing overlay.
3. **Settings & API Key Dialog (`<dialog closedby="any">`):**
   - Native top-layer modal with backdrop blur, `Esc` + outside-click light-dismiss fallback, visible Close button, and masked API key inputs (`type="password"`) with per-provider connection test buttons.
4. **Before / After Split Comparator:**
   - Smooth pointer-draggable vertical divider (`0%–100%`) directly over the central canvas stage so users verify pixel/baseline alignment without opening a separate window.

---

## 6. Motion & Feedback Rules

- Micro-transitions (`150ms cubic-bezier(0.2, 0.8, 0.2, 1)`) for panels, mode switches, and hover states.
- Respect `@media (prefers-reduced-motion: reduce)` by disabling animated transitions.
- Loading states on AI operations display deterministic or clear status banners and disable duplicate submission.
