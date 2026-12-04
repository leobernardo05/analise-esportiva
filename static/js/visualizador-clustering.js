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
    mostrar(0);
    opcoes.hidden = false;
});
