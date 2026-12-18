document.querySelectorAll('[data-visualizador]').forEach((visualizador) => {
    const opcoes = visualizador.querySelector('.opcoes-graficos');
    const botoes = Array.from(opcoes.querySelectorAll('button'));
    const figuras = botoes.map((botao) =>
        document.getElementById(botao.getAttribute('aria-controls'))
    );

    function mostrar(indiceSelecionado) {
        botoes.forEach((botao, indice) => {
            const ativo = indice === indiceSelecionado;
            botao.setAttribute('aria-pressed', String(ativo));
            figuras[indice].hidden = !ativo;
        });
    }

    botoes.forEach((botao, indice) => {
        botao.addEventListener('click', () => mostrar(indice));
    });
    function indiceDaAncora(hash) {
        return figuras.findIndex((figura) => '#' + figura.id === hash);
    }

    document.querySelectorAll('.link-evidencia').forEach((link) => {
        link.addEventListener('click', (evento) => {
            const indice = indiceDaAncora(link.hash);
            if (indice < 0 || evento.defaultPrevented || evento.button !== 0 ||
                evento.ctrlKey || evento.metaKey || evento.shiftKey || evento.altKey) return;

            evento.preventDefault();
            if (window.location.hash !== link.hash) {
                window.history.pushState(null, '', link.hash);
            }
            mostrar(indice);
            botoes[indice].focus({ preventScroll: true });
            visualizador.scrollIntoView({ block: 'start' });
        });
    });

    window.addEventListener('hashchange', () => {
        const indice = indiceDaAncora(window.location.hash);
        if (indice >= 0) mostrar(indice);
    });

    const indiceInicial = indiceDaAncora(window.location.hash);
    mostrar(indiceInicial >= 0 ? indiceInicial : 0);
    opcoes.hidden = false;
});

const resumoTabelaGrupos = document.getElementById('dados-completos-grupos');
const painelTabelaGrupos = resumoTabelaGrupos?.closest('details.detalhe-resultado');

if (painelTabelaGrupos) {
    function abrirTabelaPelaAncora() {
        if (window.location.hash !== '#' + resumoTabelaGrupos.id) return;
        painelTabelaGrupos.open = true;
        painelTabelaGrupos.scrollIntoView({ block: 'start' });
    }

    window.addEventListener('hashchange', abrirTabelaPelaAncora);
    abrirTabelaPelaAncora();

    document.querySelectorAll('.link-dados-grupo[href="#dados-completos-grupos"]').forEach((link) => {
        link.addEventListener('click', (evento) => {
            if (evento.defaultPrevented || evento.button !== 0 ||
                evento.ctrlKey || evento.metaKey || evento.shiftKey || evento.altKey) return;

            evento.preventDefault();
            if (window.location.hash !== link.hash) {
                window.history.pushState(null, '', link.hash);
            }
            abrirTabelaPelaAncora();
            resumoTabelaGrupos.focus({ preventScroll: true });
        });
    });
}
