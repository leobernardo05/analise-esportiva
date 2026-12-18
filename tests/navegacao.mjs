// Teste opcional em navegador real. Node 22+, Chrome com perfil isolado e Flask local.
// node tests/navegacao.mjs <porta de depuração do Chrome> [porta do Flask]
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { setTimeout as esperar } from 'node:timers/promises';

const porta = Number(process.argv[2]);
const origem = 'http://127.0.0.1:' + Number(process.argv[3] || 5000);
const chrome = 'http://127.0.0.1:' + porta;
const aba = await (await fetch(chrome + '/json/new?about:blank', {method: 'PUT'})).json();
const ws = new WebSocket(aba.webSocketDebuggerUrl);
let id = 0;

async function enviar(method, params) {
    ws.send(JSON.stringify({id: ++id, method, params}));
    while (true) {
        const [evento] = await once(ws, 'message', {signal: AbortSignal.timeout(30000)});
        const resposta = JSON.parse(evento.data);
        if (resposta.id !== id) continue;
        assert(!resposta.error, resposta.error?.message);
        return resposta.result;
    }
}

async function avaliar(expression) {
    const r = await enviar('Runtime.evaluate', {expression, returnByValue: true});
    assert(!r.exceptionDetails, r.exceptionDetails?.exception?.description);
    return r.result.value;
}

async function abrir(caminho) {
    const url = origem + caminho;
    await enviar('Page.navigate', {url});
    for (let i = 0; i < 200; i++) {
        if (await avaliar("document.readyState === 'complete' && location.href === " + JSON.stringify(url))) return;
        await esperar(100);
    }
    assert.fail('Falha ao carregar ' + caminho);
}

try {
    await once(ws, 'open');
    await abrir('/?time=Boston+Celtics&variavel=AST');
    assert(await avaliar(`[...document.querySelectorAll('.nav-projeto:first-child a[href*="#"]')]
        .every(a => a.search === location.search && document.querySelector(a.hash))`));
    await avaliar("document.querySelector('.sidebar-nav a[href$=\"#distribuicao\"]').click()");
    await esperar(500);
    assert.equal(await avaliar('location.search + location.hash'), '?time=Boston+Celtics&variavel=AST#distribuicao');
    assert.equal(await avaliar("document.querySelectorAll('.nav-projeto:last-child a').length"), 6);
    await abrir('/selecao-variaveis?metodo=LASSO&top=10');
    assert(await avaliar("document.querySelector('#individual').innerText.includes('Nenhum coeficiente ativo')"));
    assert(await avaliar(`[...document.querySelectorAll('.nav-projeto:last-child a')]
        .every(a => a.search === location.search && document.querySelector(a.hash))`));

    for (const rota of ['/clustering', '/clustering/comparar', '/clustering/equipes']) {
        await abrir(rota + '#dados-completos-grupos');
        const painel = "document.querySelector('#dados-completos-grupos').closest('details')";
        assert(await avaliar(painel + '.open'), rota);
        await avaliar(painel + '.open = false');
        await avaliar("document.querySelector('.acordeao-grupo summary').click()");
        await avaliar(`document.querySelector('a[href="#dados-completos-grupos"]').click()`);
        assert(await avaliar(painel + '.open'), rota);
        await avaliar("location.hash = 'grafico-radar'");
        await esperar(100);
        assert(await avaliar("!document.querySelector('#grafico-radar').hidden"));
        await avaliar(painel + '.open = false');
        await avaliar("location.hash = 'dados-completos-grupos'");
        await esperar(100);
        assert(await avaliar(painel + '.open'), rota);
    }
    console.log('Navegação e tabelas verificadas nas cinco páginas.');
} finally {
    ws.close();
    await fetch(chrome + '/json/close/' + aba.id);
}
