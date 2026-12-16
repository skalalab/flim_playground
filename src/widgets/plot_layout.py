"""Responsive layout for the 2D distribution's square plotting area."""
import numpy as np
import streamlit as st

# Chrome and Edge cannot build a longer string. Streamlit's chart serializes
# Plotly's copy of the whole figure to apply its theme, so a larger figure fails
# in the browser with "RangeError: Invalid string length".
BROWSER_STRING_LIMIT = 2**29 - 24
# Plotly sends a number array as base64 (about 11 characters a value) and, once
# drawn, keeps the decoded copy beside it as _inputArray, which JSON writes as
# "index":value. Measured in Chrome at 600k points: 49 characters a coordinate.
SENT_CHARS_PER_NUMBER = 11
BROWSER_CHARS_PER_NUMBER = 50
# Let charts come close to each limit. In Chrome the browser estimate ran about
# 2% above the measured copy (246M at 600k points, 411M at 1M), so 97% of the
# estimate is about 95% of the real limit.
SIZE_HEADROOM = 0.97


def _per_point_arrays(fig):
    """Every array a figure sends point by point: coordinates, labels and styles.

    A heatmap's z is left out on purpose. Measured in Chrome at 100k rows x 40 features, x, z and
    customdata take 24, 33 and 31 characters a value: 88, against the 100 counted for x and customdata.
    """
    for trace in fig.data:
        for name in ("x", "y", "text", "customdata"):
            yield getattr(trace, name, None)
        marker = getattr(trace, "marker", None)
        for name in ("color", "size", "symbol", "opacity"):
            yield getattr(marker, name, None) if marker is not None else None


def _array_chars(values, chars_per_number):
    if values is None or np.ndim(values) == 0:
        return 0
    array = np.asarray(values)
    if array.size == 0:
        return 0
    if array.dtype.kind in "biuf":
        return array.size * chars_per_number
    # Strings travel as a JSON list: their own length plus quotes and a comma.
    sample = array.ravel()[::max(1, array.size // 1000)]
    return int(array.size * (np.mean([len(str(value)) for value in sample]) + 3))


def sent_figure_chars(fig):
    """Rough length of the figure JSON the server sends to the browser."""
    return sum(_array_chars(values, SENT_CHARS_PER_NUMBER) for values in _per_point_arrays(fig))


def browser_figure_chars(fig):
    """Rough length of the string Streamlit's chart builds from Plotly's copy."""
    return sum(_array_chars(values, BROWSER_CHARS_PER_NUMBER) for values in _per_point_arrays(fig))


def _max_message_chars():
    # Megabytes; the figure JSON is ASCII, one byte a character.
    return st.get_option("server.maxMessageSize") * 1e6


def figure_size_message(fig, separated=False):
    """A message to show instead of a chart too large to send or draw, else None.

    Past either limit the chart would only show a raw error: Streamlit's message
    size error on the server, or a RangeError from the browser.
    """
    if (browser_figure_chars(fig) <= SIZE_HEADROOM * BROWSER_STRING_LIMIT
            and sent_figure_chars(fig) <= SIZE_HEADROOM * _max_message_chars()):
        return None
    points = sum(np.size(trace.x) for trace in fig.data
                 if getattr(trace, "x", None) is not None and np.size(trace.x) > 1)
    advice = ("Separate by draws every point again in each panel, so choose fewer "
              "Separate by levels or filter the data to fewer rows."
              if separated else "Filter the data to fewer rows.")
    return (f"This chart has too many points for the browser to draw: {points:,} points "
            f"in one chart. {advice}")


def phasor_chart(fig, *, key):
    """Size the full-width Phasor category view using native chart margins.

    Plotly's scaleanchor/constrain settings retain physical G/S aspect in
    fullscreen. Normal chart height follows the available plotting width.
    """
    meta = fig.layout.meta
    if not isinstance(meta, dict) or not meta.get("phasor_subplot_layout"):
        st.plotly_chart(fig, width="stretch", key=key)
        return
    st.html("""
        <style>
        .st-key-phasor_subplot_plot [data-testid="stElementContainer"] { min-height: 0; }
        </style>
        <script>
        (() => {
            window._flimPhasorCleanup?.();
            let graph, observedRoot, frame;
            let mounted = false, disposed = false;
            const update = () => {
                const root = document.querySelector('.st-key-phasor_subplot_plot');
                if (!root && mounted) { cleanup(); return; }
                mounted ||= !!root;
                const next = root?.querySelector('.js-plotly-plot');
                if (next !== graph || root !== observedRoot) {
                    graph?.removeListener?.('plotly_afterplot', schedule);
                    resizeObserver.disconnect();
                    graph = next?.on ? next : undefined;
                    observedRoot = root;
                    graph?.on('plotly_afterplot', schedule);
                    if (root) resizeObserver.observe(root);
                    if (graph) {
                        resizeObserver.observe(graph);
                        const fullscreen = graph.closest('[data-testid="stFullScreenFrame"]');
                        if (fullscreen) resizeObserver.observe(fullscreen);
                    }
                }
                const layout = graph?._fullLayout;
                const ratio = layout?.meta?.phasor_subplot_layout?.plot_height;
                if (!layout?._size || !Number.isFinite(ratio) || ratio <= 0) return;
                const fullscreen = graph.closest('[data-testid="stFullScreenFrame"]');
                if (fullscreen && getComputedStyle(fullscreen).position === 'fixed') return;
                const {w, t, b} = layout._size;
                if (w <= 0) return;
                const container = graph.closest('[data-testid="stElementContainer"]');
                const height = `${Math.round(w * ratio + t + b)}px`;
                if (container && container.style.height !== height) container.style.height = height;
            };
            const schedule = () => {
                if (disposed) return;
                cancelAnimationFrame(frame);
                frame = requestAnimationFrame(update);
            };
            const resizeObserver = new ResizeObserver(schedule);
            const observer = new MutationObserver(schedule);
            const cleanup = () => {
                disposed = true;
                observer.disconnect();
                resizeObserver.disconnect();
                cancelAnimationFrame(frame);
                graph?.removeListener?.('plotly_afterplot', schedule);
                if (window._flimPhasorCleanup === cleanup) delete window._flimPhasorCleanup;
            };
            observer.observe(document.body, {childList: true, subtree: true});
            window._flimPhasorCleanup = cleanup;
            schedule();
        })();
        </script>
    """, unsafe_allow_javascript=True)
    with st.container(key="phasor_subplot_plot"):
        st.plotly_chart(fig, width="stretch", height="stretch", key=key)


def hierarchical_clustering_chart(fig, *, key):
    """Keep the Color-by legend a fixed pixel drop under the Z score bar at any chart height.

    The bar hangs from the plot's top edge in pixels, but Plotly places a legend only as a
    fraction of the plot height, which fullscreen changes. The figure carries the drop in
    ``meta.legend_top_px`` and the browser turns it into the fraction for the height it drew.
    """
    with st.container(key="hierarchical_clustering_plot"):
        # Inside the chart's container with its gap closed, so the script adds no space above the chart.
        st.html("""
        <style>.st-key-hierarchical_clustering_plot { gap: 0; }</style>
        <script>
        (() => {
            window._flimClusterLegendCleanup?.();
            let graph, frame;
            let mounted = false, disposed = false;
            const update = () => {
                const root = document.querySelector('.st-key-hierarchical_clustering_plot');
                if (!root && mounted) { cleanup(); return; }
                mounted ||= !!root;
                const next = root?.querySelector('.js-plotly-plot');
                if (next !== graph) {
                    graph?.removeListener?.('plotly_afterplot', schedule);
                    graph = next?.on ? next : undefined;
                    graph?.on('plotly_afterplot', schedule);
                }
                const layout = graph?._fullLayout;
                const drop = layout?.meta?.legend_top_px;
                if (!layout?._size || !layout.legend || !Number.isFinite(drop) || layout._size.h <= 0) return;
                const y = 1 - drop / layout._size.h;
                if (Math.abs(y - layout.legend.y) > 1e-6) window.Plotly.relayout(graph, {'legend.y': y});
            };
            const schedule = () => {
                if (disposed) return;
                cancelAnimationFrame(frame);
                frame = requestAnimationFrame(update);
            };
            const observer = new MutationObserver(schedule);
            const cleanup = () => {
                disposed = true;
                observer.disconnect();
                cancelAnimationFrame(frame);
                graph?.removeListener?.('plotly_afterplot', schedule);
                if (window._flimClusterLegendCleanup === cleanup) delete window._flimClusterLegendCleanup;
            };
            observer.observe(document.body, {childList: true, subtree: true});
            window._flimClusterLegendCleanup = cleanup;
            schedule();
        })();
        </script>
        """, unsafe_allow_javascript=True)
        st.plotly_chart(fig, width="stretch", key=key)


def square_2d_plot(fig, *, key):
    """Keep the main axes square after resizing, styling, and legend changes.

    Streamlit stretches chart width independently of height. Plotly computes its
    label/legend margins in the browser, so size the native chart there using the
    rendered margins. The 2D distribution's X/Y domains have equal spans.
    """
    st.html("""
        <style>
        .st-key-square_2d_distribution [data-testid="stElementContainer"] {
            min-height: 0;
        }
        </style>
        <script>
        (() => {
            window._flimSquare2dCleanup?.();
            let graph;
            let frame;
            let mounted = false;
            let disposed = false;

            const update = () => {
                const root = document.querySelector('.st-key-square_2d_distribution');
                if (!root && mounted) {
                    cleanup();
                    return;
                }
                mounted ||= !!root;
                const next = root?.querySelector('.js-plotly-plot');
                if (next !== graph) {
                    graph?.removeListener?.('plotly_afterplot', schedule);
                    graph = next?.on ? next : undefined;
                    graph?.on('plotly_afterplot', schedule);
                }
                const layout = graph?._fullLayout;
                if (!layout?._size) return;
                const {l, r, t, b, w, h} = layout._size;
                const fullscreen = graph.closest('[data-testid="stFullScreenFrame"]');
                const expanded = getComputedStyle(fullscreen).position === 'fixed';
                if (!expanded) {
                    const height = Math.round(layout.width - l - r + t + b);
                    const container = graph.closest('[data-testid="stElementContainer"]');
                    const target = `${height}px`;
                    if (container.style.height !== target) container.style.height = target;
                }

                // Fullscreen fixes the canvas to the viewport. Fit both the main
                // axes and their marginals into a centered square inside it.
                // Restore the full domains on exit; data ranges remain independent.
                const changes = {};
                for (const [axis, span] of [
                    ['xaxis', expanded ? Math.min(1, h / w) : 1],
                    ['yaxis', expanded ? Math.min(1, w / h) : 1],
                ]) {
                    const start = (1 - span) / 2;
                    // Constant/small groups, and Marginal Plot Type = None, leave
                    // the strip axes unused; the main axes then take the block.
                    const main = layout[axis + '2'] ? 0.9 * span : span;
                    const mainAxes = axis === 'yaxis' ? [axis, 'yaxis3'] : [axis];
                    for (const [name, domain] of [
                        ...mainAxes.map(name => [name, [start, start + main]]),
                        [axis + '2', [start + 0.9 * span, start + span]],
                    ]) {
                        if (!layout[name]) continue;
                        if (domain.some((value, i) => Math.abs(value - layout[name].domain[i]) > 1e-6)) {
                            changes[name + '.domain'] = domain;
                        }
                    }
                }
                if (Object.keys(changes).length) window.Plotly.relayout(graph, changes);
            };
            const schedule = () => {
                if (disposed) return;
                cancelAnimationFrame(frame);
                frame = requestAnimationFrame(update);
            };
            const observer = new MutationObserver(schedule);
            const cleanup = () => {
                disposed = true;
                observer.disconnect();
                cancelAnimationFrame(frame);
                graph?.removeListener?.('plotly_afterplot', schedule);
                if (window._flimSquare2dCleanup === cleanup) {
                    delete window._flimSquare2dCleanup;
                }
            };
            observer.observe(document.body, {childList: true, subtree: true});
            window._flimSquare2dCleanup = cleanup;
            schedule();
        })();
        </script>
    """, unsafe_allow_javascript=True)
    with st.container(key="square_2d_distribution"):
        st.plotly_chart(fig, width="stretch", height="stretch", key=key)


def dimension_reduction_chart(fig, *, key, container_key="dimension_reduction_plot",
                              meta_key="dimension_reduction_layout", **chart_kwargs):
    """Fit canonical facet-grid geometry using Plotly's measured browser margins.

    Normal charts fit the available width and most of the viewport height, with
    room for measured label and legend margins. Fullscreen charts keep the
    viewport size and center the same composition inside it.
    Canonical domains and paper annotations stay in metadata so repeated resizing
    cannot accumulate coordinate drift or alter the user's zoom ranges.
    ``container_key``/``meta_key`` let Dimension Reduction and the 2D separation
    grid mount the same script without clobbering each other's globals.
    ``chart_kwargs`` reach ``st.plotly_chart`` unchanged — ``on_select`` and
    ``selection_mode`` for click-to-promote — and both paths return its event,
    since a figure carrying no facet geometry is still a clickable chart.
    """
    if chart_kwargs.get("on_select") and fig.layout.clickmode is None:
        # Streamlit only supplies these when the spec carries neither, and on this
        # page it does not, so a point click never selected anything. Setting them
        # here makes the click select and keeps drag zooming, where Streamlit's own
        # default for a selectable chart would switch drag to panning.
        # selectionrevision follows the key: uirevision preserves a zoom across
        # redraws and would preserve the click's own selection too, leaving the
        # next click on the same point to merely deselect it.
        fig.update_layout(clickmode="event+select", dragmode="zoom",
                          selectionrevision=key)

    meta = fig.layout.meta
    if not isinstance(meta, dict) or not meta.get(meta_key):
        return st.plotly_chart(fig, width="stretch", key=key, **chart_kwargs)

    st.html("""
        <style>
        .st-key-__CONTAINER_KEY__ [data-testid="stElementContainer"] {
            min-height: 0;
        }
        </style>
        <script>
        (() => {
            window.__CLEANUP_GLOBAL__?.();
            let graph;
            let observedRoot;
            let frame;
            let mounted = false;
            let disposed = false;

            const update = () => {
                const root = document.querySelector('.st-key-__CONTAINER_KEY__');
                if (!root && mounted) {
                    cleanup();
                    return;
                }
                mounted ||= !!root;
                const next = root?.querySelector('.js-plotly-plot');
                if (next !== graph || root !== observedRoot) {
                    graph?.removeListener?.('plotly_afterplot', schedule);
                    resizeObserver.disconnect();
                    graph = next?.on ? next : undefined;
                    observedRoot = root;
                    graph?.on('plotly_afterplot', schedule);
                    if (root) resizeObserver.observe(root);
                    if (graph) {
                        resizeObserver.observe(graph);
                        const fullscreen = graph.closest('[data-testid="stFullScreenFrame"]');
                        if (fullscreen) resizeObserver.observe(fullscreen);
                    }
                }
                const layout = graph?._fullLayout;
                const canonical = layout?.meta?.__META_KEY__;
                const ratio = canonical?.plot_height;
                if (!layout?._size || !Number.isFinite(ratio) || ratio <= 0) return;
                const {w, h, l, r, t, b} = layout._size;
                if (w <= 0 || h <= 0) return;
                const fullscreen = graph.closest('[data-testid="stFullScreenFrame"]');
                const expanded = fullscreen && getComputedStyle(fullscreen).position === 'fixed';
                if (!expanded) {
                    const container = graph.closest('[data-testid="stElementContainer"]');
                    // Read the full parent width so a previously capped chart can
                    // grow again. A height-only viewport resize also matters.
                    const availableInnerWidth = Math.max(1, root.getBoundingClientRect().width - l - r);
                    const heightCap = Math.max(300, Math.round(window.innerHeight * 0.85));
                    // Large legends may need more than the height budget; keep
                    // the map useful rather than shrinking it to a few pixels.
                    const innerHeight = Math.min(availableInnerWidth * ratio,
                        Math.max(120, heightCap - t - b));
                    const targetWidth = `${Math.round(innerHeight / ratio + l + r)}px`;
                    const targetHeight = `${Math.round(innerHeight + t + b)}px`;
                    if (container) {
                        if (container.style.width !== targetWidth) container.style.width = targetWidth;
                        if (container.style.height !== targetHeight) container.style.height = targetHeight;
                    }
                }

                const sx = expanded ? Math.min(1, h / (w * ratio)) : 1;
                const sy = expanded ? Math.min(1, w * ratio / h) : 1;
                const changes = {};
                const transform = (value, span) => (1 - span) / 2 + value * span;
                const differs = (value, current) => !Number.isFinite(current)
                    || Math.abs(value - current) > 1e-6;
                for (const [axis, base] of Object.entries(canonical.axes || {})) {
                    if (!layout[axis]?.domain) continue;
                    const span = axis.startsWith('x') ? sx : sy;
                    const domain = base.map(value => transform(value, span));
                    if (domain.some((value, i) => differs(value, layout[axis].domain[i]))) {
                        changes[axis + '.domain'] = domain;
                    }
                }
                for (const [index, base] of (canonical.annotations || []).entries()) {
                    const current = layout.annotations?.[index];
                    if (!current) continue;
                    for (const [coordinate, span] of [['x', sx], ['y', sy]]) {
                        // Coordinates referenced to an axis domain already follow
                        // that domain and must not be transformed a second time.
                        if (base[coordinate + 'ref'] !== 'paper'
                            || !Number.isFinite(base[coordinate])) continue;
                        const value = transform(base[coordinate], span);
                        if (differs(value, current[coordinate])) {
                            changes[`annotations[${index}].${coordinate}`] = value;
                        }
                    }
                }
                const xAxes = Object.keys(canonical.axes || {}).filter(axis => axis.startsWith('x'));
                // Measure only after the domains/annotations reach their target
                // positions, so entering fullscreen cannot measure stale labels.
                if (xAxes.length > 1 && !Object.keys(changes).length) {
                    const labels = [...graph.querySelectorAll('.infolayer .annotation')]
                        .map(node => node.getBoundingClientRect()).filter(box => box.width > 0);
                    if (labels.length) {
                        const rightDomain = Math.max(...xAxes.map(axis => layout[axis].domain[1]));
                        const rightEdge = graph.getBoundingClientRect().left
                            + layout._size.l + w * rightDomain;
                        const required = Math.max(12,
                            Math.ceil(Math.max(...labels.map(box => box.right)) - rightEdge + 12));
                        // Fullscreen may leave an intentional aspect-ratio gutter.
                        // Reserve label overflow from the composition edge, not
                        // the inner canvas edge, and retain other auto margins.
                        if (Math.abs(required - layout.margin.r) > 1) changes['margin.r'] = required;
                    }
                }
                if (Object.keys(changes).length) window.Plotly.relayout(graph, changes);
            };
            const schedule = () => {
                if (disposed) return;
                cancelAnimationFrame(frame);
                frame = requestAnimationFrame(update);
            };
            const resizeObserver = new ResizeObserver(schedule);
            const observer = new MutationObserver(schedule);
            const cleanup = () => {
                disposed = true;
                observer.disconnect();
                resizeObserver.disconnect();
                window.removeEventListener('resize', schedule);
                cancelAnimationFrame(frame);
                graph?.removeListener?.('plotly_afterplot', schedule);
                if (window.__CLEANUP_GLOBAL__ === cleanup) {
                    delete window.__CLEANUP_GLOBAL__;
                }
            };
            window.addEventListener('resize', schedule);
            observer.observe(document.body, {childList: true, subtree: true});
            window.__CLEANUP_GLOBAL__ = cleanup;
            schedule();
        })();
        </script>
    """.replace("__CONTAINER_KEY__", container_key)
       .replace("__META_KEY__", meta_key)
       .replace("__CLEANUP_GLOBAL__", f"_flim_{container_key}_cleanup"),
       unsafe_allow_javascript=True)
    with st.container(key=container_key):
        return st.plotly_chart(fig, width="stretch", height="stretch", key=key,
                               **chart_kwargs)
