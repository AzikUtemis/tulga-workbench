// Tulga AI Workbench — Этап 3B: Персистентные чаты (SQLite), Multi-LoRA, Память Sleep-Time и DPO

const sendBtn = document.getElementById('sendBtn');
const promptInput = document.getElementById('promptInput');
const messagesContainer = document.getElementById('messagesContainer');
const tokensInspector = document.getElementById('tokensInspector');
const tpsValue = document.getElementById('tpsValue');
const ttftValue = document.getElementById('ttftValue');

const generationModeSelect = document.getElementById('generationModeSelect');
const modeHintText = document.getElementById('modeHintText');
const headerModeText = document.getElementById('headerModeText');
const activeModelPill = document.getElementById('activeModelPill');

const loraModeGroup = document.getElementById('loraModeGroup');
const loraModeSelect = document.getElementById('loraModeSelect');
const loraRouteTag = document.getElementById('loraRouteTag');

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

// Gemini API Key
const geminiApiKeyInput = document.getElementById('geminiApiKeyInput');
const toggleApiKeyBtn = document.getElementById('toggleApiKeyBtn');

// Правая панель: вкладки, Multi-LoRA веса, Память Sleep-Time и Каскад
const rtabButtons = document.querySelectorAll('.rtab-btn');
const rtabContents = document.querySelectorAll('.rtab-content');
const agentTabDot = document.getElementById('agentTabDot');
const pipelineStatePill = document.getElementById('pipelineStatePill');

const barRuLogic = document.getElementById('barRuLogic');
const valRuLogic = document.getElementById('valRuLogic');
const barKzNative = document.getElementById('barKzNative');
const valKzNative = document.getElementById('valKzNative');
const barPsyche = document.getElementById('barPsyche');
const valPsyche = document.getElementById('valPsyche');
const barAnimeRp = document.getElementById('barAnimeRp');
const valAnimeRp = document.getElementById('valAnimeRp');

const dpoCounterBadge = document.getElementById('dpoCounterBadge');
const refreshMemoryBtn = document.getElementById('refreshMemoryBtn');
const memMoodValue = document.getElementById('memMoodValue');
const memStageValue = document.getElementById('memStageValue');
const memSarcasmBadge = document.getElementById('memSarcasmBadge');
const memTrustFill = document.getElementById('memTrustFill');
const memTrustValue = document.getElementById('memTrustValue');
const memSubtextNote = document.getElementById('memSubtextNote');
const memEpisodesList = document.getElementById('memEpisodesList');
const memReflectionsList = document.getElementById('memReflectionsList');

const criticScorePill = document.getElementById('criticScorePill');
const criticSummaryText = document.getElementById('criticSummaryText');
const valCoherence = document.getElementById('valCoherence');
const valLength = document.getElementById('valLength');
const valBoundary = document.getElementById('valBoundary');
const valAlphabet = document.getElementById('valAlphabet');
const valConfidence = document.getElementById('valConfidence');
const cascadeLogList = document.getElementById('cascadeLogList');

// Глобальное состояние активного чата
let activeChatId = null;
let personaTemplates = {};
let memoryRefreshTimer = null;

// =============================================================================
//               1. API KEY (LOCALSTORAGE) И ПЕРЕКЛЮЧЕНИЕ ВКЛАДОК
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

if (geminiApiKeyInput) {
    const rawSaved = localStorage.getItem('tulga_gemini_api_key') || '';
    const cleanedSaved = extractCleanGeminiKey(rawSaved);
    if (cleanedSaved !== rawSaved) {
        localStorage.setItem('tulga_gemini_api_key', cleanedSaved);
    }
    if (cleanedSaved) geminiApiKeyInput.value = cleanedSaved;

    const handleKeySync = () => {
        const cleaned = extractCleanGeminiKey(geminiApiKeyInput.value);
        if (geminiApiKeyInput.value !== cleaned) {
            geminiApiKeyInput.value = cleaned;
        }
        localStorage.setItem('tulga_gemini_api_key', cleaned);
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
            toggleApiKeyBtn.textContent = '🙈';
        } else {
            geminiApiKeyInput.type = 'password';
            toggleApiKeyBtn.textContent = '👁️';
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

function switchRightTab(tabId) {
    rtabButtons.forEach(btn => btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId));
    rtabContents.forEach(panel => panel.classList.toggle('active', panel.id === tabId));
    if (tabId === 'agentsTab' && agentTabDot) {
        agentTabDot.classList.remove('active');
    }
}

rtabButtons.forEach(btn => {
    btn.addEventListener('click', () => switchRightTab(btn.getAttribute('data-tab')));
});

// =============================================================================
//               2. РЕЖИМЫ ГЕНЕРАЦИИ И ВЕСА MULTI-LORA
// =============================================================================
const MODE_META = {
    llama_multi_lora: {
        pill: '🚀 Multi-LoRA: Qwen2.5-1.5B',
        header: 'MULTI-LORA (QWEN 1.5B)',
        badge: 'Multi-LoRA',
        hint: 'Локальный C++ движок llama-server с горячим переключением 4 GGUF LoRA и кэшированием префикса.'
    },
    direct_cloud: {
        pill: '🧠 Cloud API (Gemini-2.5-Flash)',
        header: 'CLOUD API (GEMINI)',
        badge: 'Gemini',
        hint: 'Прямая облачная генерация через Google Gemini 2.5 Flash.'
    },
    direct_qwen: {
        pill: '⚡ Legacy: Qwen-0.5B (PyTorch)',
        header: 'LEGACY (QWEN 0.5B)',
        badge: 'Qwen-0.5B',
        hint: 'Запасной режим PyTorch 0.5B (для защиты).'
    },
    cascade: {
        pill: '🎓 Каскад: Char-LM ➔ Word-LM ➔ Qwen',
        header: 'КАСКАД (5 АГЕНТОВ)',
        badge: 'Каскад',
        hint: 'Демонстрация поэтапной проверки Char-LM и Word-LM Критиком с перехватом Qwen.'
    }
};

function syncModeUI() {
    const mode = generationModeSelect.value;
    const meta = MODE_META[mode] || MODE_META.llama_multi_lora;
    activeModelPill.textContent = meta.pill;
    headerModeText.textContent = meta.header;
    modeHintText.textContent = meta.hint;

    if (loraModeGroup) {
        loraModeGroup.classList.toggle('hidden', mode !== 'llama_multi_lora');
    }
    if (mode === 'cascade') {
        switchRightTab('agentsTab');
    }
}

generationModeSelect.addEventListener('change', () => {
    syncModeUI();
    resetAgentMonitor();
});

if (loraModeSelect) {
    loraModeSelect.addEventListener('change', () => {
        loraRouteTag.textContent = loraModeSelect.value;
    });
}

function updateLoraBars(weights) {
    const w = weights || {};
    const items = [
        { key: 'lora_ru_logic', bar: barRuLogic, val: valRuLogic },
        { key: 'lora_kz_native', bar: barKzNative, val: valKzNative },
        { key: 'lora_psyche', bar: barPsyche, val: valPsyche },
        { key: 'lora_anime_rp', bar: barAnimeRp, val: valAnimeRp }
    ];
    for (const item of items) {
        const num = Number(w[item.key] || 0);
        const pct = Math.max(0, Math.min(100, num * 100));
        if (item.bar) item.bar.style.width = `${pct.toFixed(0)}%`;
        if (item.val) item.val.textContent = num.toFixed(2);
    }
}

function formatLoraShortText(weights) {
    if (!weights || typeof weights !== 'object') return '';
    const map = [
        ['lora_ru_logic', 'ru'],
        ['lora_kz_native', 'kz'],
        ['lora_psyche', 'psyche'],
        ['lora_anime_rp', 'anime']
    ];
    const parts = [];
    for (const [key, label] of map) {
        const val = Number(weights[key] || 0);
        if (val > 0) parts.push(`${label}: ${val.toFixed(2)}`);
    }
    return parts.join(' · ');
}

// =============================================================================
//               3. DYNAMIC PERSONA PROFILER И ШАПКА ЧАТА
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
    activeChatCharName.textContent = getEffectiveCharacterName();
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

    const origText = generateProfileBtn.textContent;
    generateProfileBtn.disabled = true;
    generateProfileBtn.textContent = '⏳ Генерация досье...';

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
        generateProfileBtn.textContent = origText;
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
//               4. ПЕРСИСТЕНТНЫЕ ЧАТЫ (SQLITE) И ПАМЯТЬ SLEEP-TIME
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
    memSarcasmBadge.textContent = 'без иронии';
    memSarcasmBadge.className = 'sarcasm-pill';
    memTrustFill.style.width = '50%';
    memTrustValue.textContent = '50/100';
    memSubtextNote.textContent = 'Диалог только начался.';
    memEpisodesList.innerHTML = '<div class="mem-empty">Пока нет сохраненных эпизодов.</div>';
    memReflectionsList.innerHTML = '<div class="mem-empty">Рефлексии появятся каждые 10 реплик.</div>';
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
        empty.textContent = 'Пока нет значимых эпизодов (тривиальные приветствия пропускаются).';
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

    // Рефлексии
    memReflectionsList.innerHTML = '';
    const refs = memData.reflections || [];
    if (refs.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'mem-empty';
        empty.textContent = 'Рефлексии появятся по мере развития диалога (каждые 10 реплик).';
        memReflectionsList.appendChild(empty);
    } else {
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
            empty.textContent = 'Сохранённых чатов пока нет. Начните диалог или выберите персонажа в «Настройках».';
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
            badge.textContent = (MODE_META[chat.model_mode] && MODE_META[chat.model_mode].badge) || chat.model_mode || 'Multi-LoRA';

            top.appendChild(title);
            top.appendChild(badge);
            item.appendChild(top);

            const meta = document.createElement('div');
            meta.className = 'chat-item-meta';

            const sub = document.createElement('span');
            sub.className = 'chat-item-sub';
            sub.textContent = `${chat.universe || chat.title || 'Свободный мир'} · ${chat.message_count ?? 0} сообщ.`;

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
            cloneBtn.textContent = '📋 Клонировать';
            cloneBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                cloneChat(chat.id);
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'btn-chat-act danger';
            delBtn.textContent = '🗑 Удалить';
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

        if (chat.model_mode && MODE_META[chat.model_mode]) {
            generationModeSelect.value = chat.model_mode;
            syncModeUI();
        }
        updateChatHeaderMeta();

        // Отрисовка истории сообщений
        messagesContainer.innerHTML = '';
        const msgs = chat.messages || [];
        if (msgs.length === 0) {
            const sys = document.createElement('div');
            sys.className = 'msg system-msg';
            sys.textContent = 'История этого чата пуста. Напишите первую реплику!';
            messagesContainer.appendChild(sys);
        } else {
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
            if (lastWeights) updateLoraBars(lastWeights);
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
    messagesContainer.innerHTML = '<div class="msg system-msg"><div class="msg-content">Новый диалог. Настройте персонажа или введите реплику.</div></div>';
    tokensInspector.innerHTML = '<span class="inspector-empty">Поток токенов и вероятностей появится здесь...</span>';
    updateLoraBars({});
    resetAgentMonitor();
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
//               5. СООБЩЕНИЯ, ТЕЛЕМЕТРИЯ ОТВЕТА И DPO-ФИДБЭК
// =============================================================================
function appendUserBubble(text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg user-msg';

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    bubble.textContent = text;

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
    bubble.textContent = text;

    const footerHost = document.createElement('div');
    msgDiv.appendChild(bubble);
    msgDiv.appendChild(footerHost);

    messagesContainer.appendChild(msgDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    return { msgDiv, bubble, footerHost };
}

async function applyChosenToChat(chatId, messageId, aiObj, applyBtn) {
    applyBtn.disabled = true;
    applyBtn.textContent = 'Применение...';
    try {
        const resp = await fetch(
            `/api/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/apply_chosen`,
            { method: 'POST' }
        );
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (data.new_content && aiObj && aiObj.bubble) {
            aiObj.bubble.textContent = data.new_content;
            aiObj.bubble.classList.add('flash-highlight');
            setTimeout(() => aiObj.bubble.classList.remove('flash-highlight'), 1000);
        }
        applyBtn.textContent = '✓ Применено в историю';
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
    txt.textContent = chosenText || 'Пара сохранена в data/experience_dpo.jsonl';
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
            applyBtn.textContent = '✓ Применено в историю';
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
            upBtn.textContent = '👍 Одобрено';
            downBtn.classList.remove('voted-down');
            downBtn.textContent = '👎 Исправить';
            downBtn.disabled = false;
        } else {
            downBtn.classList.add('voted-down');
            downBtn.textContent = '👎 Сохранено в DPO ✓';
            upBtn.classList.remove('voted-up');
            upBtn.textContent = '👍';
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
        upBtn.className = 'btn-dpo';
        upBtn.textContent = '👍';
        upBtn.title = 'Хороший ответ';

        const downBtn = document.createElement('button');
        downBtn.type = 'button';
        downBtn.className = 'btn-dpo';
        downBtn.textContent = '👎 Исправить';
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

        // Восстановление персистентного DPO-фидбэка из SQLite при открытии чата
        const fb = info.dpoFeedback || null;
        if (fb && fb.rating === 'up') {
            upBtn.classList.add('voted-up');
            upBtn.textContent = '👍 Одобрено';
            upBtn.disabled = true;
        } else if (fb && fb.rating === 'down') {
            downBtn.classList.add('voted-down');
            downBtn.textContent = '👎 Сохранено в DPO ✓';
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
            saveBtn.textContent = 'Сохранение...';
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
//               6. ОТПРАВКА СООБЩЕНИЯ (AUTO-CREATE CHAT + SSE)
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
sendBtn.onclick = sendPrompt;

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

    // Удаляем стартовый системный баннер при первой реплике
    const firstSys = messagesContainer.querySelector('.system-msg');
    if (firstSys && messagesContainer.children.length === 1) {
        firstSys.remove();
    }

    appendUserBubble(text);
    promptInput.value = '';
    sendBtn.disabled = true;

    const aiObj = appendAiBubble('');
    tokensInspector.innerHTML = '';

    if (selectedMode === 'cascade') {
        resetAgentMonitor();
        cascadeLogList.innerHTML = '';
        if (pipelineStatePill) {
            pipelineStatePill.textContent = 'В работе...';
            pipelineStatePill.className = 'pipeline-state-pill running';
        }
        if (agentTabDot) agentTabDot.classList.add('active');
    }

    let streamState = {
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
        if (!aiObj.bubble.textContent) {
            aiObj.bubble.textContent = `Не удалось получить ответ от сервера (${err.message}).`;
        }
    } finally {
        sendBtn.disabled = false;
        if (pipelineStatePill && selectedMode === 'cascade') {
            pipelineStatePill.textContent = 'Готово ✓';
            pipelineStatePill.className = 'pipeline-state-pill done';
        }
        if (streamState.chatId) {
            loadChats();
            scheduleMemoryRefresh(streamState.chatId);
        }
    }
}

function handleSSEEvent(data, aiObj, streamState) {
    if (data.event === 'lora_routed') {
        if (data.lora_weights) {
            streamState.loraWeights = data.lora_weights;
            updateLoraBars(data.lora_weights);
        }
        return;
    }

    if ((data.event === 'token' || data.event === undefined) && typeof data.token === 'string' && data.token.length > 0 && !data.done) {
        aiObj.bubble.textContent += data.token;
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

        const chip = document.createElement('span');
        chip.className = 'token-chip';
        chip.textContent = data.token.replace(/ /g, '␣').replace(/\n/g, '↵');
        if (data.prob !== undefined) {
            const prob = document.createElement('span');
            prob.textContent = data.prob;
            chip.appendChild(prob);
        }
        tokensInspector.appendChild(chip);
        tokensInspector.scrollTop = tokensInspector.scrollHeight;
        return;
    }

    if (data.event === 'agent_start') {
        setAgentState(data.agent_id, 'running', 'В работе...', data.text);
    } else if (data.event === 'agent_done') {
        let subText = data.text;
        if (data.agent_id === 1 && data.data) {
            subText = `${data.data.lang} · ${data.data.intent_title} · ${data.data.tone}`;
        }
        setAgentState(data.agent_id, 'success', 'Готово ✓', subText);
    } else if (data.event === 'critic_verdict') {
        updateCriticDisplay(data);
        setAgentState(
            4,
            data.passed ? 'success' : 'rejected',
            data.passed ? `Одобрено (${data.score}%)` : `Брак (${data.score}%)`,
            data.summary
        );
    } else if (data.event === 'cascade_log') {
        appendCascadeEntry(data);
    } else if (data.event === 'done' || data.done) {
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
        renderMessageFooter(aiObj, {
            chatId: data.chat_id || streamState.chatId,
            messageId: data.message_id || null,
            modelUsed: data.final_model || (MODE_META[generationModeSelect.value] && MODE_META[generationModeSelect.value].badge) || '',
            loraWeights: streamState.loraWeights,
            ttftMs: streamState.ttftMs,
            tps: streamState.tps
        });
    }
}

// =============================================================================
//               7. МОНИТОРИНГ VRAM И ЛОГИ КАСКАДА
// =============================================================================
const vramFill = document.getElementById('vramFill');
const vramText = document.getElementById('vramText');
const vramDevice = document.getElementById('vramDevice');
const vramDeviceName = document.getElementById('vramDeviceName');
const headerDevice = document.getElementById('headerDevice');

async function updateDeviceInfo() {
    try {
        const response = await fetch('/api/device');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const info = await response.json();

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
        vramFill.className = 'progress-bar-fill' + (percent > 85 ? ' danger' : percent > 65 ? ' warn' : '');
    } catch (err) {
        headerDevice.textContent = 'OFFLINE';
    }
}

function resetAgentMonitor() {
    const defaultSubs = [
        '',
        'Язык (RU/KZ) · Интент · Тон',
        'Обогащение системного промпта',
        'Синтез ответа нейросетью',
        'Проверка 5 метрик качества',
        'Форматирование и отдача'
    ];

    for (let i = 1; i <= 5; i++) {
        const card = document.getElementById(`agentCard${i}`);
        const status = document.getElementById(`agentStatus${i}`);
        const sub = document.getElementById(`agentSub${i}`);
        if (card) card.className = 'agent-vitem';
        if (status) status.textContent = 'Ожидание';
        if (sub) sub.textContent = defaultSubs[i];
    }

    if (pipelineStatePill) {
        pipelineStatePill.textContent = 'Ожидание';
        pipelineStatePill.className = 'pipeline-state-pill';
    }

    criticScorePill.textContent = '— %';
    criticScorePill.className = 'critic-score-pill';
    criticSummaryText.textContent = 'Ожидание каскадной проверки...';
    valCoherence.textContent = '—';
    valLength.textContent = '—';
    valBoundary.textContent = '—';
    valAlphabet.textContent = '—';
    valConfidence.textContent = '—';

    cascadeLogList.innerHTML = '<div class="cascade-entry info">Готов к логированию шагов каскада (Char-LM ➔ Word-LM ➔ Qwen).</div>';
}

function setAgentState(agentId, state, statusText, subText = null) {
    const card = document.getElementById(`agentCard${agentId}`);
    const status = document.getElementById(`agentStatus${agentId}`);
    const sub = document.getElementById(`agentSub${agentId}`);
    if (!card) return;

    card.className = `agent-vitem ${state}`;
    if (statusText && status) status.textContent = statusText;
    if (subText && sub) sub.textContent = subText;
}

function updateCriticDisplay(data) {
    const score = data.score ?? 0;
    const passed = Boolean(data.passed);

    criticScorePill.textContent = `${score}% ${passed ? '✓ ОДОБРЕНО' : '✗ БРАК'}`;
    criticScorePill.className = `critic-score-pill ${passed ? 'passed' : 'rejected'}`;
    criticSummaryText.textContent = data.summary || '';

    if (data.metrics) {
        valCoherence.textContent = `${data.metrics.coherence ?? 0}%`;
        valLength.textContent = `${data.metrics.length ?? 0}%`;
        valBoundary.textContent = `${data.metrics.boundary ?? 0}%`;
        valAlphabet.textContent = `${data.metrics.alphabet ?? 0}%`;
        valConfidence.textContent = `${data.metrics.confidence ?? 0}%`;
    }
}

function appendCascadeEntry(data) {
    const timeStr = new Date().toLocaleTimeString('ru-RU', { hour12: false });
    const entry = document.createElement('div');
    entry.className = `cascade-entry ${data.status || 'info'}`;
    entry.textContent = `[${timeStr}] ${data.text || ''}`;
    cascadeLogList.appendChild(entry);
    cascadeLogList.scrollTop = cascadeLogList.scrollHeight;
}

// =============================================================================
//               8. ИНИЦИАЛИЗАЦИЯ ПРИ ЗАГРУЗКЕ СТРАНИЦЫ
// =============================================================================
syncModeUI();
loadPersonaTemplates();
loadChats();
updateDeviceInfo();
setInterval(updateDeviceInfo, 3500);
