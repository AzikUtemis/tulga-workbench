// Tulga AI Workbench — Dual-Tier Multi-LoRA (1.5B / 3B), Hybrid Memory, Sleep-Time & DPO UI

const sendBtn = document.getElementById('sendBtn');
const promptInput = document.getElementById('promptInput');
const messagesContainer = document.getElementById('messagesContainer');
const quickPromptsBar = document.getElementById('quickPromptsBar');
const heroEmptyState = document.getElementById('heroEmptyState');
const heroMonogram = document.getElementById('heroMonogram');
const heroCharTitle = document.getElementById('heroCharTitle');

const tpsValue = document.getElementById('tpsValue');
const ttftValue = document.getElementById('ttftValue');
const tierIndicatorPill = document.getElementById('tierIndicatorPill');

const generationModeSelect = document.getElementById('generationModeSelect');
const optLlamaMultiLora = document.getElementById('optLlamaMultiLora');
const modeHintText = document.getElementById('modeHintText');
const headerModeText = document.getElementById('headerModeText');
const activeModelPill = document.getElementById('activeModelPill');

const loraModeGroup = document.getElementById('loraModeGroup');
const loraModeSelect = document.getElementById('loraModeSelect');
const loraRouteTag = document.getElementById('loraRouteTag');
const loraBaseModelLabel = document.getElementById('loraBaseModelLabel');
const loraBarsList = document.getElementById('loraBarsList');

const charNameInput = document.getElementById('charNameInput');
const charUniverseInput = document.getElementById('charUniverseInput');
const generateProfileBtn = document.getElementById('generateProfileBtn');
const personaSelect = document.getElementById('personaSelect');
const systemPrompt = document.getElementById('systemPrompt');

// Вкладки левой панели и управление чатами
const ltabButtons = document.querySelectorAll('.ltab-btn');
const ltabContents = document.querySelectorAll('.ltab-content');
const newChatBtn = document.getElementById('newChatBtn');
const clearChatBtn = document.getElementById('clearChatBtn');
const cloneActiveChatBtn = document.getElementById('cloneActiveChatBtn');
const chatListContainer = document.getElementById('chatListContainer');
const activeChatCharName = document.getElementById('activeChatCharName');
const activeChatUniverse = document.getElementById('activeChatUniverse');

// Gemini API Key (<details>)
const geminiApiKeyInput = document.getElementById('geminiApiKeyInput');
const toggleApiKeyBtn = document.getElementById('toggleApiKeyBtn');
const apiKeyStatusBadge = document.getElementById('apiKeyStatusBadge');

// Правая панель: Память Sleep-Time и DPO
const dpoCounterBadge = document.getElementById('dpoCounterBadge');
const refreshMemoryBtn = document.getElementById('refreshMemoryBtn');
const memMoodValue = document.getElementById('memMoodValue');
const memStageValue = document.getElementById('memStageValue');
const memSarcasmBadge = document.getElementById('memSarcasmBadge');
const memTrustFill = document.getElementById('memTrustFill');
const memTrustValue = document.getElementById('memTrustValue');
const memSubtextNote = document.getElementById('memSubtextNote');
const memEpisodesList = document.getElementById('memEpisodesList');
const memReflectionsSection = document.getElementById('memReflectionsSection');
const memReflectionsList = document.getElementById('memReflectionsList');

// Мониторинг VRAM
const vramFill = document.getElementById('vramFill');
const vramText = document.getElementById('vramText');
const vramDevice = document.getElementById('vramDevice');
const vramDeviceName = document.getElementById('vramDeviceName');
const headerDevice = document.getElementById('headerDevice');

// Глобальное состояние
let activeChatId = null;
let personaTemplates = {};
let memoryRefreshTimer = null;
let currentModelTier = null;       // '3b' | '1.5b' | null
let currentLoadedAdapters = [];    // реальный список адаптеров активного тира от бэкенда
let lastLoraWeights = {};

const ADAPTER_OPTION_LABELS = {
    lora_ru_acting_3b: 'RU · ru_acting_3b (Ролеплей RU)',
    lora_kz_acting_3b: 'KZ · kz_acting_3b (Казахский KZ)',
    lora_ru_logic: 'RU · ru_logic (Логика RU)',
    lora_kz_native: 'KZ · kz_native (Казахский KZ)',
    lora_psyche: 'psyche (Психология)',
    lora_anime_rp: 'anime_rp (Ролеплей)'
};

// =============================================================================
//          0. ВЕКТОРНЫЕ ИКОНКИ LUCIDE (INLINE SVG) И ФОРМАТТЕР ТЕКСТА
// =============================================================================
const LUCIDE_ICON_DEFS = {
    eye: [
        ['path', { d: 'M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0' }],
        ['circle', { cx: '12', cy: '12', r: '3' }]
    ],
    'eye-off': [
        ['path', { d: 'M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 2.49' }],
        ['path', { d: 'M14.084 14.158a3 3 0 0 1-4.242-4.242' }],
        ['path', { d: 'M17.479 17.499a10.75 10.75 0 0 1-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143' }],
        ['path', { d: 'm2 2 20 20' }]
    ],
    sparkles: [
        ['path', { d: 'M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z' }],
        ['path', { d: 'M20 3v4' }],
        ['path', { d: 'M22 5h-4' }]
    ],
    loader: [
        ['path', { d: 'M21 12a9 9 0 1 1-6.219-8.56' }]
    ],
    copy: [
        ['rect', { width: '14', height: '14', x: '8', y: '8', rx: '2', ry: '2' }],
        ['path', { d: 'M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2' }]
    ],
    'trash-2': [
        ['path', { d: 'M3 6h18' }],
        ['path', { d: 'M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6' }],
        ['path', { d: 'M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2' }],
        ['line', { x1: '10', x2: '10', y1: '11', y2: '17' }],
        ['line', { x1: '14', x2: '14', y1: '11', y2: '17' }]
    ],
    'thumbs-up': [
        ['path', { d: 'M7 10v12' }],
        ['path', { d: 'M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z' }]
    ],
    'thumbs-down': [
        ['path', { d: 'M17 14V2' }],
        ['path', { d: 'M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z' }]
    ],
    check: [
        ['path', { d: 'M20 6 9 17l-5-5' }]
    ]
};

function createLucideIcon(name, size = 15, extraClass = '') {
    const svgNs = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNs, 'svg');
    svg.setAttribute('width', String(size));
    svg.setAttribute('height', String(size));
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.75');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    if (extraClass) {
        svg.setAttribute('class', extraClass);
    }

    const shapes = LUCIDE_ICON_DEFS[name] || [];
    for (const [tag, attrs] of shapes) {
        const el = document.createElementNS(svgNs, tag);
        for (const [k, v] of Object.entries(attrs)) {
            el.setAttribute(k, v);
        }
        svg.appendChild(el);
    }
    return svg;
}

function setButtonWithIcon(btn, iconName, labelText = '', size = 15, spin = false) {
    if (!btn) return;
    btn.textContent = '';
    btn.appendChild(createLucideIcon(iconName, size, spin ? 'icon-spin' : ''));
    if (labelText) {
        const span = document.createElement('span');
        span.textContent = labelText;
        btn.appendChild(span);
    }
}

function renderFormattedRoleplayText(element, rawText) {
    if (!element) return;
    element.textContent = '';
    const str = String(rawText || '');
    if (!str) return;

    const parts = str.split(/(\*[^*\n]{1,240}\*)/g);
    const frag = document.createDocumentFragment();
    for (const part of parts) {
        if (!part) continue;
        if (part.length >= 3 && part.startsWith('*') && part.endsWith('*') && !part.includes('\n')) {
            const em = document.createElement('em');
            em.className = 'rp-action';
            em.textContent = part;
            frag.appendChild(em);
        } else {
            frag.appendChild(document.createTextNode(part));
        }
    }
    element.appendChild(frag);
}

function setQuickPromptsVisible(visible) {
    if (heroEmptyState) {
        heroEmptyState.classList.toggle('hidden', !visible);
    }
    if (quickPromptsBar) {
        quickPromptsBar.classList.toggle('hidden', !visible);
    }
    if (messagesContainer) {
        messagesContainer.classList.toggle('hidden', visible);
    }
}

function computeMonogram(name) {
    const cleaned = String(name || '').replace(/[()«»"']/g, ' ').trim();
    if (!cleaned) return 'AI';
    const words = cleaned.split(/\s+/).filter(Boolean);
    if (words.length >= 2) {
        return (words[0][0] + words[1][0]).toUpperCase();
    }
    return cleaned.slice(0, 2).toUpperCase();
}

function resizeComposerInput() {
    if (!promptInput) return;
    promptInput.style.height = 'auto';
    const nextHeight = Math.min(150, Math.max(36, promptInput.scrollHeight));
    promptInput.style.height = `${nextHeight}px`;
}

if (promptInput) {
    promptInput.addEventListener('input', resizeComposerInput);
}

// =============================================================================
//          1. API KEY (LOCALSTORAGE + СТАТУС В <DETAILS>) И ВКЛАДКИ
// =============================================================================
function extractCleanGeminiKey(raw) {
    if (!raw) return '';
    const str = String(raw);
    const match = str.match(/(AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-\.]{20,})/);
    if (match) {
        return match[1];
    }
    const trimmed = str.replace(/[\r\n\t"']+/g, '').trim();
    if (/curl\s/i.test(trimmed) || /https?:\/\//i.test(trimmed)) {
        return '';
    }
    return trimmed;
}

function updateApiKeyStatusBadge() {
    if (!apiKeyStatusBadge) return;
    const hasKey = Boolean(geminiApiKeyInput && geminiApiKeyInput.value.trim());
    apiKeyStatusBadge.textContent = hasKey ? 'Ключ задан' : 'Не задан';
    apiKeyStatusBadge.classList.toggle('is-set', hasKey);
}

if (geminiApiKeyInput) {
    const rawSaved = localStorage.getItem('tulga_gemini_api_key') || '';
    const cleanedSaved = extractCleanGeminiKey(rawSaved);
    if (cleanedSaved !== rawSaved) {
        localStorage.setItem('tulga_gemini_api_key', cleanedSaved);
    }
    if (cleanedSaved) geminiApiKeyInput.value = cleanedSaved;
    updateApiKeyStatusBadge();

    const handleKeySync = () => {
        const cleaned = extractCleanGeminiKey(geminiApiKeyInput.value);
        if (geminiApiKeyInput.value !== cleaned) {
            geminiApiKeyInput.value = cleaned;
        }
        localStorage.setItem('tulga_gemini_api_key', cleaned);
        updateApiKeyStatusBadge();
    };

    geminiApiKeyInput.addEventListener('input', handleKeySync);
    geminiApiKeyInput.addEventListener('paste', () => {
        setTimeout(handleKeySync, 0);
    });
}

if (toggleApiKeyBtn && geminiApiKeyInput) {
    toggleApiKeyBtn.addEventListener('click', () => {
        if (geminiApiKeyInput.type === 'password') {
            geminiApiKeyInput.type = 'text';
            setButtonWithIcon(toggleApiKeyBtn, 'eye-off', '', 15);
        } else {
            geminiApiKeyInput.type = 'password';
            setButtonWithIcon(toggleApiKeyBtn, 'eye', '', 15);
        }
    });
}

function switchLeftTab(tabId) {
    ltabButtons.forEach(btn => btn.classList.toggle('active', btn.getAttribute('data-ltab') === tabId));
    ltabContents.forEach(panel => panel.classList.toggle('active', panel.id === tabId));
}

ltabButtons.forEach(btn => {
    btn.addEventListener('click', () => switchLeftTab(btn.getAttribute('data-ltab')));
});

// =============================================================================
//          2. ДИНАМИЧЕСКИЙ ТИР (1.5B / 3B) И ВЕСА MULTI-LORA
// =============================================================================
function formatTierModelTitle(tier) {
    if (!tier) return 'Qwen2.5';
    return `Qwen2.5-${String(tier).toUpperCase()}`;
}

function getModeMeta(mode) {
    const tierTitle = formatTierModelTitle(currentModelTier);
    const tierUpper = currentModelTier ? `QWEN2.5-${String(currentModelTier).toUpperCase()}` : 'DUAL-TIER';
    const map = {
        llama_multi_lora: {
            pill: currentModelTier ? `Multi-LoRA · ${tierTitle}` : 'Dual-Tier Multi-LoRA',
            header: `MULTI-LORA (${tierUpper})`,
            badge: currentModelTier ? `Multi-LoRA ${String(currentModelTier).toUpperCase()}` : 'Multi-LoRA',
            hint: 'Локальный C++ движок llama-server с ML-маршрутизацией GGUF LoRA, q8_0 KV-Cache и кэшированием префикса.'
        },
        llama_3b: {
            pill: 'Multi-LoRA · Qwen2.5-3B',
            header: 'MULTI-LORA (QWEN2.5-3B)',
            badge: 'Multi-LoRA 3B',
            hint: 'Локальный C++ движок Qwen2.5-3B с q8_0 KV-Cache, Flash Attention и горячим переключением LoRA.'
        },
        direct_cloud: {
            pill: 'Cloud API · Gemini Flash',
            header: 'CLOUD API (GEMINI)',
            badge: 'Gemini',
            hint: 'Прямая облачная генерация через Google Gemini Flash.'
        },
        direct_qwen: {
            pill: 'PyTorch · Qwen-0.5B',
            header: 'LEGACY (QWEN 0.5B)',
            badge: 'Qwen-0.5B',
            hint: 'Локальный режим PyTorch Qwen2.5-0.5B.'
        },
        cascade: {
            pill: 'Каскад · Char / Word / Qwen',
            header: 'КАСКАД (5 АГЕНТОВ)',
            badge: 'Каскад',
            hint: 'Демонстрационная поэтапная проверка Char-LM и Word-LM Критиком с перехватом Qwen.'
        }
    };
    return map[mode] || map.llama_multi_lora;
}

function syncLoraSelectorOptions(adapters) {
    if (!loraModeSelect) return;
    const prevValue = loraModeSelect.value || 'auto';
    const list = Array.isArray(adapters) ? adapters : [];

    const desiredValues = ['auto', ...list, 'base_only'];
    const currentValues = Array.from(loraModeSelect.options).map(o => o.value);
    if (desiredValues.join('|') === currentValues.join('|')) {
        return;
    }

    loraModeSelect.innerHTML = '';
    const optAuto = document.createElement('option');
    optAuto.value = 'auto';
    optAuto.textContent = 'Авто (ML-роутер интентов)';
    loraModeSelect.appendChild(optAuto);

    for (const key of list) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = ADAPTER_OPTION_LABELS[key] || key.replace(/^lora_/, '');
        loraModeSelect.appendChild(opt);
    }

    const optBase = document.createElement('option');
    optBase.value = 'base_only';
    optBase.textContent = 'Чистая база (0.00 LoRA)';
    loraModeSelect.appendChild(optBase);

    loraModeSelect.value = desiredValues.includes(prevValue) ? prevValue : 'auto';
    if (loraRouteTag) {
        loraRouteTag.textContent = loraModeSelect.value;
    }
}

function syncTierState(tier, loadedAdapters) {
    let changed = false;
    if (tier && tier !== currentModelTier) {
        currentModelTier = String(tier).toLowerCase();
        changed = true;
    }
    if (Array.isArray(loadedAdapters)) {
        const prevKey = currentLoadedAdapters.join(',');
        const nextKey = loadedAdapters.join(',');
        if (prevKey !== nextKey) {
            currentLoadedAdapters = [...loadedAdapters];
            changed = true;
        }
        syncLoraSelectorOptions(currentLoadedAdapters);
    }

    if (optLlamaMultiLora && currentModelTier) {
        optLlamaMultiLora.textContent = `Multi-LoRA (${formatTierModelTitle(currentModelTier)})`;
    }
    if (loraBaseModelLabel) {
        loraBaseModelLabel.textContent = currentModelTier
            ? `Base Qwen ${currentModelTier.toUpperCase()} (W₀)`
            : 'Base Qwen (W₀)';
    }
    if (tierIndicatorPill && currentModelTier) {
        tierIndicatorPill.textContent = `QWEN ${currentModelTier.toUpperCase()}`;
    }

    if (changed) {
        syncModeUI();
        updateLoraBars(lastLoraWeights);
    }
}

function syncModeUI() {
    const mode = generationModeSelect.value;
    const meta = getModeMeta(mode);
    activeModelPill.textContent = meta.pill;
    headerModeText.textContent = meta.header;
    modeHintText.textContent = meta.hint;

    if (loraModeGroup) {
        loraModeGroup.classList.toggle('hidden', mode !== 'llama_multi_lora' && mode !== 'llama_3b');
    }
}

generationModeSelect.addEventListener('change', syncModeUI);

if (loraModeSelect) {
    loraModeSelect.addEventListener('change', () => {
        if (loraRouteTag) loraRouteTag.textContent = loraModeSelect.value;
    });
}

function formatAdapterDisplayName(key) {
    return String(key || '').replace(/^lora_/, '');
}

function updateLoraBars(weights) {
    lastLoraWeights = (weights && typeof weights === 'object') ? { ...weights } : {};
    if (!loraBarsList) return;

    const orderedKeys = [...currentLoadedAdapters];
    for (const k of Object.keys(lastLoraWeights)) {
        if (!orderedKeys.includes(k)) {
            orderedKeys.push(k);
        }
    }

    loraBarsList.innerHTML = '';
    if (orderedKeys.length === 0) {
        const note = document.createElement('div');
        note.className = 'lora-empty-note';
        note.textContent = currentModelTier
            ? 'Чистая базовая модель (0 активных LoRA)'
            : 'Ожидание инициализации адаптеров…';
        loraBarsList.appendChild(note);
        return;
    }

    for (const key of orderedKeys) {
        const num = Number(lastLoraWeights[key] || 0);
        const pct = Math.max(0, Math.min(100, num * 100));
        const isActive = num > 0.001;

        const row = document.createElement('div');
        row.className = `lora-row${isActive ? ' is-active' : ''}`;

        const nameSpan = document.createElement('span');
        nameSpan.className = 'lora-name';
        nameSpan.textContent = formatAdapterDisplayName(key);
        nameSpan.title = key;

        const barBg = document.createElement('div');
        barBg.className = 'lora-bar-bg';

        const barFill = document.createElement('div');
        barFill.className = 'lora-bar-fill fill-mint';
        barFill.style.width = `${pct.toFixed(0)}%`;
        barBg.appendChild(barFill);

        const valSpan = document.createElement('span');
        valSpan.className = 'lora-val';
        valSpan.textContent = num.toFixed(2);

        row.appendChild(nameSpan);
        row.appendChild(barBg);
        row.appendChild(valSpan);
        loraBarsList.appendChild(row);
    }
}

function formatLoraShortText(weights) {
    if (!weights || typeof weights !== 'object') return '';
    const shortLabels = {
        lora_ru_acting_3b: 'ru_3b',
        lora_kz_acting_3b: 'kz_3b',
        lora_ru_logic: 'ru_logic',
        lora_kz_native: 'kz',
        lora_psyche: 'psyche',
        lora_anime_rp: 'anime'
    };
    const parts = [];
    for (const [key, rawVal] of Object.entries(weights)) {
        const val = Number(rawVal || 0);
        if (val > 0) {
            const label = shortLabels[key] || formatAdapterDisplayName(key);
            parts.push(`${label}: ${val.toFixed(2)}`);
        }
    }
    return parts.join(' · ');
}

// =============================================================================
//          3. DYNAMIC PERSONA PROFILER, HERO EMPTY STATE И ШАПКА ЧАТА
// =============================================================================
function getEffectiveCharacterName() {
    const typed = charNameInput.value.trim();
    if (typed) return typed;
    const tpl = personaTemplates[personaSelect.value];
    if (tpl && tpl.name) return tpl.name;
    const m = systemPrompt.value.match(/ты\s*[—\-:]\s*([^\.,\n\(]+)/i);
    return m ? m[1].trim() : 'Собеседник';
}

function updateChatHeaderMeta() {
    const charName = getEffectiveCharacterName();
    activeChatCharName.textContent = charName;
    if (heroCharTitle) {
        heroCharTitle.textContent = charName;
    }
    if (heroMonogram) {
        heroMonogram.textContent = computeMonogram(charName);
    }

    const univ = charUniverseInput.value.trim();
    if (univ) {
        activeChatUniverse.textContent = univ;
        activeChatUniverse.classList.remove('hidden');
    } else {
        activeChatUniverse.textContent = '';
        activeChatUniverse.classList.add('hidden');
    }
    cloneActiveChatBtn.disabled = !activeChatId;
}

async function loadPersonaTemplates() {
    try {
        const response = await fetch('/api/personas');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        personaTemplates = (await response.json()).personas || {};
        if (!activeChatId) applyPersonaTemplate();
    } catch (err) {
        console.error('Ошибка загрузки шаблонов:', err);
    }
}

function applyPersonaTemplate() {
    const template = personaTemplates[personaSelect.value];
    if (template) {
        systemPrompt.value = template.personality || '';
        if (!activeChatId) {
            charNameInput.value = template.name || '';
            charUniverseInput.value = '';
        }
        updateChatHeaderMeta();
    }
}

personaSelect.addEventListener('change', () => {
    if (personaSelect.value === 'custom') {
        systemPrompt.focus();
    } else {
        applyPersonaTemplate();
    }
});

charNameInput.addEventListener('input', updateChatHeaderMeta);
charUniverseInput.addEventListener('input', updateChatHeaderMeta);

systemPrompt.addEventListener('input', () => {
    const template = personaTemplates[personaSelect.value];
    if (template && systemPrompt.value !== template.personality) {
        personaSelect.value = 'custom';
    }
});

async function generatePersonaDossier() {
    const charName = charNameInput.value.trim();
    const universe = charUniverseInput.value.trim();

    if (!charName) {
        charNameInput.focus();
        charNameInput.classList.add('input-error');
        setTimeout(() => charNameInput.classList.remove('input-error'), 800);
        return;
    }

    generateProfileBtn.disabled = true;
    setButtonWithIcon(generateProfileBtn, 'loader', 'Генерация досье…', 15, true);

    try {
        const response = await fetch('/api/profile_persona', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                character_name: charName,
                universe: universe,
                gemini_api_key: geminiApiKeyInput ? geminiApiKeyInput.value.trim() : ''
            })
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();

        if (data.system_prompt) {
            personaSelect.value = 'custom';
            systemPrompt.value = data.system_prompt;
            systemPrompt.classList.add('flash-highlight');
            setTimeout(() => systemPrompt.classList.remove('flash-highlight'), 1000);
            updateChatHeaderMeta();
        }
    } catch (err) {
        console.error('Ошибка профилировщика:', err);
    } finally {
        generateProfileBtn.disabled = false;
        setButtonWithIcon(generateProfileBtn, 'sparkles', 'Сгенерировать досье', 15, false);
    }
}

generateProfileBtn.addEventListener('click', generatePersonaDossier);
charNameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        e.preventDefault();
        generatePersonaDossier();
    }
});
charUniverseInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        e.preventDefault();
        generatePersonaDossier();
    }
});

// =============================================================================
//          4. ПЕРСИСТЕНТНЫЕ ЧАТЫ (SQLITE) И ПАМЯТЬ SLEEP-TIME
// =============================================================================
function formatRelativeTime(isoStr) {
    if (!isoStr) return '';
    try {
        const d = new Date(isoStr);
        return d.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' }) +
            ' · ' + d.toLocaleDateString('ru-RU', { day: '2-digit', month: '2-digit' });
    } catch {
        return '';
    }
}

function resetMemoryPanel() {
    memMoodValue.textContent = 'нейтральный';
    memStageValue.textContent = 'знакомство';
    memSarcasmBadge.textContent = 'прямой тон';
    memSarcasmBadge.className = 'sarcasm-pill';
    memTrustFill.style.width = '50%';
    memTrustValue.textContent = '50/100';
    memSubtextNote.textContent = 'Диалог только начался.';
    memEpisodesList.innerHTML = '<div class="mem-empty">Пока нет сохраненных эпизодов.</div>';
    memReflectionsList.innerHTML = '';
    if (memReflectionsSection) {
        memReflectionsSection.classList.add('hidden');
    }
}

function renderMemoryPanel(memData) {
    if (!memData) {
        resetMemoryPanel();
        return;
    }

    if (memData.dpo_count !== undefined) {
        dpoCounterBadge.textContent = `DPO: ${memData.dpo_count}`;
    }

    const mood = memData.mood_state || {};
    memMoodValue.textContent = mood.mood || 'нейтральный';
    memStageValue.textContent = mood.relationship_stage || 'знакомство';

    const hasSarcasm = Boolean(mood.sarcasm_detected);
    memSarcasmBadge.textContent = hasSarcasm ? 'сарказм/ирония' : 'прямой тон';
    memSarcasmBadge.className = `sarcasm-pill ${hasSarcasm ? 'detected' : ''}`;

    const trust = Math.max(0, Math.min(100, Number(mood.trust ?? 50)));
    memTrustFill.style.width = `${trust}%`;
    memTrustValue.textContent = `${trust}/100`;
    memSubtextNote.textContent = mood.subtext_note || 'Подтекст отслеживается в фоне.';

    // Эпизоды памяти
    memEpisodesList.innerHTML = '';
    const episodes = memData.episodes || [];
    if (episodes.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'mem-empty';
        empty.textContent = 'Пока нет значимых эпизодов.';
        memEpisodesList.appendChild(empty);
    } else {
        for (const ep of episodes) {
            const card = document.createElement('div');
            card.className = 'episode-card';

            const top = document.createElement('div');
            top.className = 'episode-top';

            const sum = document.createElement('div');
            sum.className = 'episode-summary';
            sum.textContent = ep.summary || '';

            const badge = document.createElement('span');
            badge.className = 'imp-badge';
            badge.textContent = `${ep.importance || 5}/10`;

            top.appendChild(sum);
            top.appendChild(badge);
            card.appendChild(top);

            if (ep.keywords) {
                const kwWrap = document.createElement('div');
                kwWrap.className = 'kw-list';
                const kws = String(ep.keywords).split(',').map(s => s.trim()).filter(Boolean).slice(0, 5);
                for (const kw of kws) {
                    const chip = document.createElement('span');
                    chip.className = 'kw-chip';
                    chip.textContent = kw;
                    kwWrap.appendChild(chip);
                }
                if (kws.length > 0) card.appendChild(kwWrap);
            }

            memEpisodesList.appendChild(card);
        }
    }

    // Рефлексии (блок скрыт, пока список пуст)
    memReflectionsList.innerHTML = '';
    const refs = memData.reflections || [];
    if (refs.length === 0) {
        if (memReflectionsSection) {
            memReflectionsSection.classList.add('hidden');
        }
    } else {
        if (memReflectionsSection) {
            memReflectionsSection.classList.remove('hidden');
        }
        for (const ref of refs) {
            const card = document.createElement('div');
            card.className = 'reflection-card';

            const cat = document.createElement('span');
            cat.className = 'ref-cat-badge';
            cat.textContent = ref.category || 'relationship';

            const txt = document.createElement('div');
            txt.className = 'reflection-text';
            txt.textContent = ref.insight || '';

            card.appendChild(cat);
            card.appendChild(txt);
            memReflectionsList.appendChild(card);
        }
    }
}

async function loadChatMemory(chatId) {
    if (!chatId) {
        resetMemoryPanel();
        return;
    }
    try {
        const resp = await fetch(`/api/chats/${encodeURIComponent(chatId)}/memory`);
        if (!resp.ok) return;
        const data = await resp.json();
        renderMemoryPanel(data);
    } catch (err) {
        console.error('Ошибка загрузки памяти чата:', err);
    }
}

function scheduleMemoryRefresh(chatId) {
    if (memoryRefreshTimer) clearTimeout(memoryRefreshTimer);
    if (!chatId) return;
    memoryRefreshTimer = setTimeout(() => {
        if (activeChatId === chatId) loadChatMemory(chatId);
    }, 4000);
}

refreshMemoryBtn.addEventListener('click', () => {
    if (activeChatId) loadChatMemory(activeChatId);
});

async function loadChats() {
    try {
        const resp = await fetch('/api/chats');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (data.dpo_count !== undefined) {
            dpoCounterBadge.textContent = `DPO: ${data.dpo_count}`;
        }

        const chats = data.chats || [];
        chatListContainer.innerHTML = '';

        if (chats.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'chats-empty';
            empty.textContent = 'Сохранённых чатов пока нет. Начните диалог или настройте персонажа.';
            chatListContainer.appendChild(empty);
            return;
        }

        for (const chat of chats) {
            const item = document.createElement('div');
            item.className = `chat-item${chat.id === activeChatId ? ' active' : ''}`;

            const top = document.createElement('div');
            top.className = 'chat-item-top';

            const title = document.createElement('span');
            title.className = 'chat-item-title';
            title.textContent = chat.character_name || chat.title || 'Без имени';

            const badge = document.createElement('span');
            badge.className = 'chat-mode-badge';
            const modeMeta = getModeMeta(chat.model_mode);
            badge.textContent = modeMeta.badge || chat.model_mode || 'Multi-LoRA';

            top.appendChild(title);
            top.appendChild(badge);
            item.appendChild(top);

            const meta = document.createElement('div');
            meta.className = 'chat-item-meta';

            const sub = document.createElement('span');
            sub.className = 'chat-item-sub';
            sub.textContent = `${chat.universe || chat.title || 'Свободный мир'} · ${chat.message_count ?? 0}`;

            const timeSpan = document.createElement('span');
            timeSpan.textContent = formatRelativeTime(chat.updated_at);

            meta.appendChild(sub);
            meta.appendChild(timeSpan);
            item.appendChild(meta);

            const actions = document.createElement('div');
            actions.className = 'chat-item-actions';

            const cloneBtn = document.createElement('button');
            cloneBtn.type = 'button';
            cloneBtn.className = 'btn-chat-act';
            setButtonWithIcon(cloneBtn, 'copy', 'Клонировать', 12);
            cloneBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                cloneChat(chat.id);
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'btn-chat-act danger';
            setButtonWithIcon(delBtn, 'trash-2', 'Удалить', 12);
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                deleteChat(chat.id, chat.character_name || chat.title);
            });

            actions.appendChild(cloneBtn);
            actions.appendChild(delBtn);
            item.appendChild(actions);

            item.addEventListener('click', () => openChat(chat.id));
            chatListContainer.appendChild(item);
        }
    } catch (err) {
        console.error('Ошибка загрузки списка чатов:', err);
    }
}

async function openChat(chatId) {
    try {
        const resp = await fetch(`/api/chats/${encodeURIComponent(chatId)}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const chat = data.chat;
        if (!chat) return;

        activeChatId = chat.id;
        charNameInput.value = chat.character_name || '';
        charUniverseInput.value = chat.universe || '';
        systemPrompt.value = chat.system_prompt || '';
        personaSelect.value = 'custom';

        if (chat.model_mode) {
            const existsInSelect = Array.from(generationModeSelect.options).some(o => o.value === chat.model_mode);
            generationModeSelect.value = existsInSelect ? chat.model_mode : 'llama_multi_lora';
            syncModeUI();
        }
        updateChatHeaderMeta();

        // Отрисовка истории сообщений или Hero Empty State
        messagesContainer.innerHTML = '';
        const msgs = chat.messages || [];
        if (msgs.length === 0) {
            setQuickPromptsVisible(true);
            updateLoraBars({});
        } else {
            setQuickPromptsVisible(false);
            let lastWeights = null;
            for (const m of msgs) {
                if (m.role === 'user') {
                    appendUserBubble(m.content);
                } else {
                    const aiObj = appendAiBubble(m.content);
                    renderMessageFooter(aiObj, {
                        chatId: chat.id,
                        messageId: m.id,
                        modelUsed: m.model_used || '',
                        loraWeights: m.lora_weights || {},
                        ttftMs: m.ttft_ms || 0,
                        tps: m.tps || 0,
                        dpoFeedback: m.dpo_feedback || null
                    });
                    if (m.lora_weights && Object.keys(m.lora_weights).length > 0) {
                        lastWeights = m.lora_weights;
                    }
                }
            }
            updateLoraBars(lastWeights || {});
        }

        messagesContainer.scrollTop = messagesContainer.scrollHeight;
        await loadChatMemory(chat.id);
        await loadChats();
    } catch (err) {
        console.error('Ошибка загрузки чата:', err);
    }
}

function resetToNewChat(openSettingsTab = true) {
    activeChatId = null;
    if (memoryRefreshTimer) clearTimeout(memoryRefreshTimer);
    messagesContainer.innerHTML = '';
    setQuickPromptsVisible(true);
    updateLoraBars({});
    if (loraRouteTag && loraModeSelect) {
        loraRouteTag.textContent = loraModeSelect.value;
    }
    resetMemoryPanel();
    updateChatHeaderMeta();
    loadChats();
    if (openSettingsTab) switchLeftTab('settingsTab');
}

async function cloneChat(chatId) {
    if (!chatId) return;
    try {
        const resp = await fetch(`/api/chats/${encodeURIComponent(chatId)}/clone`, { method: 'POST' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        if (data.chat && data.chat.id) {
            await loadChats();
            await openChat(data.chat.id);
        }
    } catch (err) {
        console.error('Ошибка клонирования чата:', err);
    }
}

async function deleteChat(chatId, label) {
    if (!confirm(`Удалить чат «${label || chatId}» и всю его память?`)) return;
    try {
        const resp = await fetch(`/api/chats/${encodeURIComponent(chatId)}`, { method: 'DELETE' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        if (activeChatId === chatId) {
            resetToNewChat(false);
        } else {
            await loadChats();
        }
    } catch (err) {
        console.error('Ошибка удаления чата:', err);
    }
}

newChatBtn.addEventListener('click', () => resetToNewChat(true));
clearChatBtn.addEventListener('click', () => resetToNewChat(true));
cloneActiveChatBtn.addEventListener('click', () => {
    if (activeChatId) cloneChat(activeChatId);
});

// =============================================================================
//          5. СООБЩЕНИЯ, ТЕЛЕМЕТРИЯ ОТВЕТА И DPO-ФИДБЭК
// =============================================================================
function appendUserBubble(text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg user-msg';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    renderFormattedRoleplayText(bubble, text);

    msgDiv.appendChild(bubble);
    messagesContainer.appendChild(msgDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    return bubble;
}

function appendAiBubble(text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg ai-msg';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    renderFormattedRoleplayText(bubble, text);

    const footerHost = document.createElement('div');
    msgDiv.appendChild(bubble);
    msgDiv.appendChild(footerHost);

    messagesContainer.appendChild(msgDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    return { msgDiv, bubble, footerHost };
}

async function applyChosenToChat(chatId, messageId, aiObj, applyBtn) {
    applyBtn.disabled = true;
    applyBtn.textContent = 'Применение…';
    try {
        const resp = await fetch(
            `/api/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/apply_chosen`,
            { method: 'POST' }
        );
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (data.new_content && aiObj && aiObj.bubble) {
            renderFormattedRoleplayText(aiObj.bubble, data.new_content);
            aiObj.bubble.classList.add('flash-highlight');
            setTimeout(() => aiObj.bubble.classList.remove('flash-highlight'), 1000);
        }
        setButtonWithIcon(applyBtn, 'check', 'Применено в историю', 13);
        applyBtn.classList.add('applied');
        applyBtn.disabled = true;
    } catch (err) {
        console.error('Ошибка применения эталона:', err);
        applyBtn.disabled = false;
        applyBtn.textContent = 'Применить в историю чата';
    }
}

function renderChosenBox(container, aiObj, chatId, messageId, chosenText, appliedToChat = false) {
    const oldBox = container.querySelector('.dpo-chosen-box');
    if (oldBox) oldBox.remove();

    const chosenBox = document.createElement('div');
    chosenBox.className = 'dpo-chosen-box';

    const bodyDiv = document.createElement('div');
    const label = document.createElement('strong');
    label.textContent = 'Эталон (chosen): ';
    const txt = document.createElement('span');
    renderFormattedRoleplayText(txt, chosenText || 'Пара сохранена в DPO-буфер');
    bodyDiv.appendChild(label);
    bodyDiv.appendChild(txt);
    chosenBox.appendChild(bodyDiv);

    if (chosenText && chatId && messageId) {
        const boxFooter = document.createElement('div');
        boxFooter.className = 'dpo-chosen-footer';

        const applyBtn = document.createElement('button');
        applyBtn.type = 'button';
        applyBtn.className = 'btn-apply-chosen';
        if (appliedToChat) {
            setButtonWithIcon(applyBtn, 'check', 'Применено в историю', 13);
            applyBtn.classList.add('applied');
            applyBtn.disabled = true;
        } else {
            applyBtn.textContent = 'Применить в историю чата';
            applyBtn.addEventListener('click', () => {
                applyChosenToChat(chatId, messageId, aiObj, applyBtn);
            });
        }
        boxFooter.appendChild(applyBtn);
        chosenBox.appendChild(boxFooter);
    }

    container.appendChild(chosenBox);
}

function setDpoButtonContent(btn, kind, labelText = '') {
    const iconName = kind === 'up' ? 'thumbs-up' : kind === 'saved' ? 'check' : 'thumbs-down';
    setButtonWithIcon(btn, iconName, labelText, 13.5);
}

async function submitDpoFeedback(payload, upBtn, downBtn, statusContainer, aiObj) {
    upBtn.disabled = true;
    downBtn.disabled = true;
    try {
        const resp = await fetch('/api/feedback/dpo', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (data.total_dpo_pairs !== undefined) {
            dpoCounterBadge.textContent = `DPO: ${data.total_dpo_pairs}`;
        }

        if (payload.rating === 'up') {
            upBtn.classList.add('voted-up');
            setDpoButtonContent(upBtn, 'up', 'Одобрено');
            downBtn.classList.remove('voted-down');
            setDpoButtonContent(downBtn, 'down', 'Исправить');
            downBtn.disabled = false;
        } else {
            downBtn.classList.add('voted-down');
            setDpoButtonContent(downBtn, 'saved', 'Сохранено в DPO');
            upBtn.classList.remove('voted-up');
            setDpoButtonContent(upBtn, 'up', '');
            upBtn.disabled = false;
            downBtn.disabled = false;
            if (statusContainer) {
                statusContainer.classList.remove('hidden');
                renderChosenBox(
                    statusContainer,
                    aiObj,
                    payload.chat_id,
                    payload.message_id,
                    data.chosen || '',
                    Boolean(data.applied_to_chat)
                );
            }
        }
        return true;
    } catch (err) {
        console.error('Ошибка DPO-фидбэка:', err);
        upBtn.disabled = false;
        downBtn.disabled = false;
        return false;
    }
}

function renderMessageFooter(aiObj, info) {
    const host = aiObj.footerHost;
    if (!host) return;
    host.innerHTML = '';

    const footer = document.createElement('div');
    footer.className = 'msg-footer';

    const meta = document.createElement('div');
    meta.className = 'msg-meta';

    if (info.modelUsed) {
        const mTag = document.createElement('span');
        mTag.className = 'meta-tag';
        mTag.textContent = info.modelUsed;
        meta.appendChild(mTag);
    }

    const loraStr = formatLoraShortText(info.loraWeights);
    if (loraStr) {
        const lTag = document.createElement('span');
        lTag.className = 'meta-tag lora-tag';
        lTag.textContent = loraStr;
        meta.appendChild(lTag);
    }

    if (info.ttftMs > 0 || info.tps > 0) {
        const sTag = document.createElement('span');
        sTag.className = 'meta-tag';
        sTag.textContent = `TTFT ${Math.round(info.ttftMs)} ms · ${Number(info.tps).toFixed(1)} t/s`;
        meta.appendChild(sTag);
    }

    footer.appendChild(meta);

    if (info.chatId && info.messageId) {
        const actions = document.createElement('div');
        actions.className = 'dpo-actions';

        const upBtn = document.createElement('button');
        upBtn.type = 'button';
        upBtn.className = 'btn-dpo btn-dpo-up';
        setDpoButtonContent(upBtn, 'up', '');
        upBtn.title = 'Хороший ответ';

        const downBtn = document.createElement('button');
        downBtn.type = 'button';
        downBtn.className = 'btn-dpo btn-dpo-down';
        setDpoButtonContent(downBtn, 'down', 'Исправить');
        downBtn.title = 'Сформировать эталон и сохранить DPO-пару';

        const fixWrap = document.createElement('div');
        fixWrap.className = 'dpo-fix-panel hidden';

        const fixRow = document.createElement('div');
        fixRow.className = 'dpo-fix-row';

        const hintInput = document.createElement('input');
        hintInput.type = 'text';
        hintInput.placeholder = 'Что не так? (например: не понял сарказм / ошибка в казахском)';

        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'btn-dpo-save';
        saveBtn.textContent = 'Сохранить DPO-пару';

        fixRow.appendChild(hintInput);
        fixRow.appendChild(saveBtn);
        fixWrap.appendChild(fixRow);

        const fb = info.dpoFeedback || null;
        if (fb && fb.rating === 'up') {
            upBtn.classList.add('voted-up');
            setDpoButtonContent(upBtn, 'up', 'Одобрено');
            upBtn.disabled = true;
        } else if (fb && fb.rating === 'down') {
            downBtn.classList.add('voted-down');
            setDpoButtonContent(downBtn, 'saved', 'Сохранено в DPO');
            if (fb.hint) hintInput.value = fb.hint;
            if (fb.chosen_text) {
                fixWrap.classList.remove('hidden');
                fixRow.classList.add('hidden');
                renderChosenBox(
                    fixWrap,
                    aiObj,
                    info.chatId,
                    info.messageId,
                    fb.chosen_text,
                    Boolean(fb.applied_to_chat)
                );
            }
        }

        upBtn.addEventListener('click', () => {
            submitDpoFeedback({
                chat_id: info.chatId,
                message_id: info.messageId,
                rating: 'up',
                correction_hint: '',
                gemini_api_key: geminiApiKeyInput ? geminiApiKeyInput.value.trim() : ''
            }, upBtn, downBtn, null, aiObj);
        });

        downBtn.addEventListener('click', () => {
            if (fixWrap.classList.contains('hidden')) {
                fixWrap.classList.remove('hidden');
                fixRow.classList.remove('hidden');
                hintInput.focus();
            } else if (fixRow.classList.contains('hidden')) {
                fixRow.classList.remove('hidden');
                saveBtn.disabled = false;
                saveBtn.textContent = 'Сохранить DPO-пару';
                hintInput.focus();
            } else if (!fixWrap.querySelector('.dpo-chosen-box')) {
                fixWrap.classList.add('hidden');
            } else {
                fixRow.classList.add('hidden');
            }
        });

        saveBtn.addEventListener('click', async () => {
            saveBtn.disabled = true;
            saveBtn.textContent = 'Сохранение…';
            const ok = await submitDpoFeedback({
                chat_id: info.chatId,
                message_id: info.messageId,
                rating: 'down',
                correction_hint: hintInput.value.trim(),
                gemini_api_key: geminiApiKeyInput ? geminiApiKeyInput.value.trim() : ''
            }, upBtn, downBtn, fixWrap, aiObj);
            if (ok) {
                fixRow.classList.add('hidden');
            }
            saveBtn.disabled = false;
            saveBtn.textContent = 'Сохранить DPO-пару';
        });

        actions.appendChild(upBtn);
        actions.appendChild(downBtn);
        footer.appendChild(actions);
        host.appendChild(footer);
        host.appendChild(fixWrap);
    } else {
        host.appendChild(footer);
    }

    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// =============================================================================
//          6. ОТПРАВКА СООБЩЕНИЯ (AUTO-CREATE CHAT + SSE)
// =============================================================================
document.querySelectorAll('.quick-chip').forEach(btn => {
    btn.addEventListener('click', () => {
        const text = btn.getAttribute('data-prompt');
        if (text && !sendBtn.disabled) {
            promptInput.value = text;
            sendPrompt();
        }
    });
});

promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendPrompt();
    }
});
sendBtn.addEventListener('click', sendPrompt);

async function ensureActiveChat(selectedMode) {
    if (activeChatId) return activeChatId;

    const charName = getEffectiveCharacterName();
    const univ = charUniverseInput.value.trim();
    const resp = await fetch('/api/chats', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            title: univ ? `${charName} (${univ})` : charName,
            character_name: charName,
            universe: univ,
            system_prompt: systemPrompt.value,
            model_mode: selectedMode
        })
    });
    if (!resp.ok) throw new Error(`Ошибка создания чата: HTTP ${resp.status}`);
    const data = await resp.json();
    if (data.chat && data.chat.id) {
        activeChatId = data.chat.id;
        updateChatHeaderMeta();
        loadChats();
    }
    return activeChatId;
}

async function sendPrompt() {
    const text = promptInput.value.trim();
    if (!text || sendBtn.disabled) return;

    const selectedMode = generationModeSelect.value;
    const selectedLoraMode = loraModeSelect ? loraModeSelect.value : 'auto';

    // Скрываем Hero Empty State и показываем ленту сообщений
    setQuickPromptsVisible(false);
    const firstSys = messagesContainer.querySelector('.system-msg');
    if (firstSys && messagesContainer.children.length === 1) {
        firstSys.remove();
    }

    appendUserBubble(text);
    promptInput.value = '';
    resizeComposerInput();
    sendBtn.disabled = true;

    const aiObj = appendAiBubble('');

    const streamState = {
        rawText: '',
        loraWeights: {},
        finalModel: '',
        ttftMs: 0,
        tps: 0,
        chatId: activeChatId,
        messageId: null
    };

    try {
        const chatId = await ensureActiveChat(selectedMode);
        streamState.chatId = chatId;

        const payload = {
            prompt: text,
            system_prompt: systemPrompt.value,
            checkpoint: 'tulga-qwen-lora',
            mode: selectedMode,
            lora_mode: selectedLoraMode,
            chat_id: chatId,
            persona_id: personaSelect.value,
            gemini_api_key: geminiApiKeyInput ? geminiApiKeyInput.value.trim() : ''
        };

        const response = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    try {
                        const eventData = JSON.parse(line.slice(6));
                        handleSSEEvent(eventData, aiObj, streamState);
                    } catch (e) {
                        console.error('Ошибка чтения SSE:', e);
                    }
                }
            }
        }
    } catch (err) {
        if (!streamState.rawText) {
            renderFormattedRoleplayText(aiObj.bubble, `Не удалось получить ответ от сервера (${err.message}).`);
        }
    } finally {
        sendBtn.disabled = false;
        if (streamState.chatId) {
            loadChats();
            scheduleMemoryRefresh(streamState.chatId);
        }
    }
}

function handleSSEEvent(data, aiObj, streamState) {
    if (data.event === 'lora_routed') {
        if (data.active_model_tier || Array.isArray(data.loaded_adapters)) {
            syncTierState(data.active_model_tier, data.loaded_adapters);
        }
        if (loraRouteTag) {
            const selVal = loraModeSelect ? loraModeSelect.value : 'auto';
            loraRouteTag.textContent = (selVal === 'auto' && data.router_intent)
                ? `auto · ${data.router_intent}`
                : selVal;
        }
        if (data.lora_weights) {
            streamState.loraWeights = data.lora_weights;
            updateLoraBars(data.lora_weights);
        }
        return;
    }

    if ((data.event === 'token' || data.event === undefined) && typeof data.token === 'string' && data.token.length > 0 && !data.done) {
        streamState.rawText += data.token;
        renderFormattedRoleplayText(aiObj.bubble, streamState.rawText);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;

        if (data.tokens_per_sec !== undefined) {
            streamState.tps = data.tokens_per_sec;
            tpsValue.innerHTML = `${data.tokens_per_sec} <small>t/s</small>`;
        }
        if (data.ttft_ms !== undefined) {
            streamState.ttftMs = data.ttft_ms;
            ttftValue.innerHTML = `${data.ttft_ms} <small>ms</small>`;
        }
        if (data.lora_weights) {
            streamState.loraWeights = data.lora_weights;
        }
        return;
    }

    if (data.event === 'done' || data.done) {
        if (data.active_model_tier || Array.isArray(data.loaded_adapters)) {
            syncTierState(data.active_model_tier, data.loaded_adapters);
        }
        if (data.tokens_per_sec !== undefined) {
            streamState.tps = data.tokens_per_sec;
            tpsValue.innerHTML = `${data.tokens_per_sec} <small>t/s</small>`;
        }
        if (data.ttft_ms !== undefined) {
            streamState.ttftMs = data.ttft_ms;
            ttftValue.innerHTML = `${data.ttft_ms} <small>ms</small>`;
        }
        if (data.lora_weights) {
            streamState.loraWeights = data.lora_weights;
            updateLoraBars(data.lora_weights);
        }
        const meta = getModeMeta(generationModeSelect.value);
        renderMessageFooter(aiObj, {
            chatId: data.chat_id || streamState.chatId,
            messageId: data.message_id || null,
            modelUsed: data.final_model || meta.badge || '',
            loraWeights: streamState.loraWeights,
            ttftMs: streamState.ttftMs,
            tps: streamState.tps
        });
    }
}

// =============================================================================
//          7. МОНИТОРИНГ VRAM И АКТИВНОГО ТИРА (/api/device)
// =============================================================================
async function updateDeviceInfo() {
    try {
        const response = await fetch('/api/device');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const info = await response.json();

        if (info.active_model_tier || Array.isArray(info.loaded_adapters)) {
            syncTierState(info.active_model_tier, info.loaded_adapters);
        }

        if (info.device === 'cpu') {
            vramDeviceName.textContent = 'CPU';
            headerDevice.textContent = 'CPU MODE';
            vramText.textContent = 'RAM режим';
            vramDevice.textContent = 'CPU';
            vramFill.style.width = '100%';
            vramFill.className = 'progress-bar-fill cpu';
            return;
        }

        const percent = (info.vram_used_gb / info.vram_total_gb) * 100;
        vramDeviceName.textContent = info.name;
        headerDevice.textContent = `${info.name.replace('NVIDIA GeForce ', '')} (${info.vram_used_gb.toFixed(1)}/${info.vram_total_gb.toFixed(0)}GB)`;
        vramText.textContent = `${info.vram_used_gb.toFixed(2)} GB / ${info.vram_total_gb.toFixed(2)} GB`;
        vramDevice.textContent = `${percent.toFixed(0)}%`;
        vramFill.style.width = `${percent.toFixed(1)}%`;
        vramFill.className = 'progress-bar-fill' + (percent > 85 ? ' danger' : percent > 70 ? ' warn' : '');
    } catch (err) {
        headerDevice.textContent = 'OFFLINE';
    }
}

// =============================================================================
//          8. ИНИЦИАЛИЗАЦИЯ ПРИ ЗАГРУЗКЕ СТРАНИЦЫ
// =============================================================================
setQuickPromptsVisible(true);
syncModeUI();
updateChatHeaderMeta();
updateLoraBars({});
loadPersonaTemplates();
loadChats();
updateDeviceInfo();
setInterval(updateDeviceInfo, 3500);
