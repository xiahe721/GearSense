# Frontend Guide

## Stack and Ownership

The client is a React 18 and TypeScript single-page application built with Vite. MDUI 2 supplies the web components and Material design tokens; Recharts supplies the charts; TanStack Query handles server queries; React Router keeps page navigation and deep links in the URL. Lucide React is available for icons that are not provided by the imported MDUI icon elements.

Key files:

- `platform/frontend/src/main.tsx`: imports MDUI, registers the icon elements, initializes appearance, and mounts the app providers.
- `platform/frontend/src/App.tsx`: session gate, route selection, page composition, and the assistant proposal hand-off. It should not grow page markup.
- `platform/frontend/src/app/`: navigation table and page guards (`navigation.ts`), shared display formatters (`formatters.ts`), and the API-backed session hook (`useSession.ts`).
- `platform/frontend/src/shell/`: application chrome. `AppShell.tsx` renders desktop and mobile navigation and top bars; `AppMenus.tsx` owns the documentation link and the theme, color, and account menus. The documentation button sits left of the color presets and opens `https://xiahe721.github.io/GearSenseDocs/` in a new tab (`noopener,noreferrer`) so wizard state is not lost.
- `platform/frontend/src/pages/workflow/`: the plan-v2 wizard: schema/preview hooks, plan reducer, MDUI controls, dynamic steps, and the right-hand step/summary rail.
- `platform/frontend/src/pages/`: one folder per page (`dashboard`, `datasets`, `import`, `workflow`, `jobs`, `models`, `predict`, `profile`, `admin`, `login`). A page owns its queries, local state, actions, and markup.
- `platform/frontend/src/pages/datasets/panels/`: dataset overview, quality, distribution charts, signal analysis, record table, and channel-definition panels.
- `platform/frontend/src/pages/import/`: the import wizard, field-mapping editor, processed-preview panel, and shared draft types.
- `platform/frontend/src/pages/jobs/`: the jobs page (queries, selection, scroll behavior) plus `JobList` and `JobDetail` view slices.
- `platform/frontend/src/components/`: shared MDUI primitives such as `Panel`, `Notice`, `MduiSelect`, `RecordActions`, `InsightList`, `ProgressDialog`, `Stat`, `Metric`, and `Markdown`.
- `platform/frontend/src/features/`: page-independent slices. `assistant/` contains the dock (`AssistantPanel`), the per-scope thread store (`store.tsx`), and the proposal cards; `evaluation/` contains confusion-matrix and multi-label evaluation views.

Assistant turns show their state: an indeterminate spinner with a phase
(`正在分析` before the first token, `正在调用 <tool>` while a tool runs,
`正在生成回答` while text streams), elapsed seconds, and a caret beside the
status while text is arriving. The status row disappears when the stream ends, so
a finished answer is visually distinct from one still being produced. A turn
restored from `sessionStorage` is never left pending.

Assistant answers are Markdown (CommonMark + GFM tables). `components/Markdown.tsx`
renders them with `react-markdown` and `remark-gfm`; raw HTML stays disabled, so
model output cannot inject markup, and links open in a new tab with
`rel="noopener noreferrer"`. The renderer is lazy-loaded: it lives in its own
chunk, fetched the first time an answer needs it, which keeps the main bundle
unchanged for users who never open the assistant. Blocks are mapped to plain
semantic tags and themed through the shared stylesheet, not through component
overrides.
- `platform/frontend/src/api/client.ts`: shared request helper, response types, validation for upload metadata, and upload functions.
- `platform/frontend/src/appearance.ts`: color presets, light/dark/automatic mode, and local preference persistence.
- `platform/frontend/src/styles.css`: global layout and component rules, responsive breakpoints, and GearSense spacing variables.

### Page module rules

- A page module may import shared components, API helpers, and formatters. It must not import another page's component, except where one page deliberately embeds another (the datasets page embeds `DatasetDetail`).
- Shared components in `components/` are presentational and do not fetch data or read the session. Data fetching belongs to the page or to a dedicated feature slice.
- Feature slices in `features/` may use the API client and shared components, but not page modules.
- Keep state close to the page or feature that owns it. Reduce duplication by moving repeated controls up to `components/` or `shell/`, not by adding another styling or API system.
- The training wizard reads `plan-schema` for every option and sends `plan-preview` after edits. It never hard-codes model or feature choices. The right rail is the only step/summary surface; the global drawer remains the left navigation.
- `JobsPage` owns the job queries and scroll behavior; `JobList` and `JobDetail` are its view slices. Derived evaluation rendering lives in `features/evaluation/`.
- `DatasetDetail` owns dataset exploration state and queries; its panels under `datasets/panels/` are presentational. An import mapping editor receives state and setters from the wizard rather than fetching on its own.

## Data and Navigation

Use the exported types and `request()` helper in `api/client.ts` for API calls. The helper adds the stored bearer token, applies the optional `VITE_API_URL` base, serializes JSON requests, and turns non-success responses into errors. Keep request/response shapes aligned with the Pydantic schemas in `platform/backend/app/schemas/api.py`.

Use TanStack Query for server-owned data that needs loading, error, refresh, or cache behavior. Keep transient controls such as an open menu or unsent form values in local component state. Page navigation is URL-backed; preserve query parameters used for deep links, such as a selected job. Logout clears the stored token and user record.

Prefer explicit loading, empty, success, and error states. Bound large tables and signal previews with server-side pagination or sampling instead of rendering entire datasets in the browser.

Feature choices in the training workflow are server-derived: read `GET /api/v1/datasets/{version_id}/feature-options` for the available feature modes, their groups, and their real dimensions for the selected dataset. Do not hard-code feature counts or assume the A6 layout; datasets with different channel roles and sample rates produce different dimensions, and modes the dataset cannot support are returned as unavailable with a reason.

## Design Tokens

Treat `styles.css` and `appearance.ts` as the source of truth. Prefer tokens over one-off values so light/dark mode and user-selected color schemes stay coherent.

### Spacing

| Token | Value | Typical use |
| --- | ---: | --- |
| `--gs-space-1` | 4px | Icon and compact control gaps. |
| `--gs-space-2` | 8px | Tight related-control spacing. |
| `--gs-space-3` | 12px | Small component gaps and padding. |
| `--gs-space-4` | 16px | Standard control and panel spacing. |
| `--gs-space-5` | 20px | Brand and intermediate spacing. |
| `--gs-space-6` | 24px | Page sections, grids, and panel padding. |
| `--gs-space-8` | 32px | Large section separation. |
| `--gs-space-12` | 48px | Wide page breathing room. |
| `--gs-space-16` | 64px | End-of-page spacing. |

Use the closest defined step; add a token only when a repeated, meaningful spacing need cannot use the existing scale. Avoid unexplained margins between repeated panels: use the parent grid or stack `gap` so vertical spacing stays consistent.

### Color and shape

- Use MDUI semantic color variables such as `--mdui-color-primary`, `--mdui-color-on-surface`, `--mdui-color-surface-container`, and the matching error, secondary, or tertiary container pairs. Do not hard-code theme colors for ordinary UI states.
- The selectable color schemes and their labels live in `appearance.ts`. Add or change a preset there and let MDUI derive the rest of the scheme.
- Use MDUI shape variables for controls and panels. Current small, medium, and large shape values are 8px, 12px, and 16px respectively; use the smaller shapes for compact operational controls and reserve larger corners for the few elements that need more emphasis.
- Reuse semantic status styling for queued, running, completed, failed, and cancelled states. Do not communicate status with color alone; include text or an accessible label.

### Layout and type

- Desktop content is centered with a 1440px maximum width. The application switches to its mobile shell at 960px and uses a narrower content gutter at 600px.
- Use the existing page, heading, grid, panel, form, and responsive classes before adding parallel layout primitives.
- Keep operational pages compact and scannable. Reserve prominent heading sizes for page titles; use the established smaller heading hierarchy inside panels and tables.
- Keep text from overflowing controls, table cells, cards, and narrow viewports. Use wrapping, truncation with a discoverable full value, or horizontal scrolling for genuinely wide data.

## Interaction and Accessibility

- Use MDUI controls for buttons, fields, menus, dialogs, lists, and layout primitives. Match each control to the action: buttons for commands, menus for option sets, segmented choices or tabs for mutually exclusive views, checkboxes for multi-select, and numeric inputs for numeric configuration.
- Give icon-only controls an `aria-label` and a useful `title`. Keep focus visible and ensure keyboard users can reach menus, forms, navigation, and dialogs.
- Associate inputs with labels; report validation and request errors next to the relevant form or result. Preserve entered values after recoverable errors.
- Respect `prefers-reduced-motion`; responsive transitions already have a reduced-motion rule in the shared stylesheet.
- Keep mobile navigation usable without changing the desktop navigation model. Check both narrow and wide layouts when adjusting shared shell or panel CSS.

## Charts and Signals

Use Recharts for data plots rather than drawing chart geometry manually. Make charts responsive with `ResponsiveContainer`, label axes with units, and keep legends and tooltips consistent with the selected signal/channel. Distinguish class and split categories with stable semantic colors. Verify that missing, non-finite, empty, and large-series values have sensible behavior.

For signal EDA, keep the selected channel, selected segment, time/frequency mode, and displayed summary metrics in sync. Frequency values must state their unit; table and waveform previews must be bounded so a large source does not freeze the page.

## Build

Run `npm ci` and `npm run build` from `platform/frontend/`. The build runs TypeScript project checks before Vite emits production assets. The package currently does not define dedicated lint or frontend test scripts; do not assume those checks ran unless they are added and executed.
