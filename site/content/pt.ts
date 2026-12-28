import type { Dict } from './types'

export const pt: Dict = {
  meta: {
    title: 'Onde será o próximo desmatamento na Amazônia? · Deforestation Predictor',
    description: 'Um percurso visual por uma tese de conclusão de curso que treina modelos de aprendizado de máquina com 22 anos de dados públicos de satélite para antecipar o desmatamento no Pará.',
  },
  nav: { home: 'Início', project: 'O projeto', system: 'O sistema', thesis: 'Tese em PDF', github: 'GitHub', switchTo: 'EN', chapters: ['Problema', 'Ideia', 'Dados', 'Métodos', 'Resultados'] },
  footer: { by: 'Tese de conclusão de curso de', code: 'Código no GitHub', thesis: 'Ler a tese', linkedin: 'LinkedIn', data: 'Dados: MapBiomas · INPE · GRIP4 · Copernicus Sentinel-2 · Google Earth Engine' },

  ui: {
    scrubber: {
      play: 'Reproduzir', pause: 'Pausar', area: 'Área de estudo', source: 'MapBiomas Coleção 10', resolution: 'pixels de 30 m',
      legend: { forest: 'Floresta', pasture: 'Pastagem', farming: 'Agricultura', water: 'Água', urbanMining: 'Urbano · mineração' },
      note: { 2000: 'Início da memória do modelo.', 2004: 'Anos de pico do desmatamento na Amazônia brasileira.', 2011: 'Ano do único mapa de estradas que o modelo vê.', 2016: 'O reservatório de Belo Monte se enche no Xingu (AOI1).', 2022: 'Rótulos usados para treinar os modelos.', 2023: 'O ano que os modelos tentam prever.' },
    },
    cellmap: {
      area: 'Área de estudo', model: 'Modelo', observed: 'Observado', predicted: 'Previsto', compare: 'Observado vs previsto', evaluate: 'Seis desfechos',
      outcomes: { persistent_predicted: 'Desmatamento antigo, previsto', new_caught: 'Desmatamento novo, detectado', new_missed: 'Desmatamento novo, não detectado', persistent_missed: 'Desmatamento antigo, não detectado', false_positive: 'Falso alarme', true_negative: 'Floresta, corretamente não sinalizada' },
      layers: { forest: 'Floresta', cleared: 'Desmatado antes de 2023', newClearing: 'Desmatado em 2023', predictedNew: 'desmatamento novo previsto', predictedPersistent: 'Previsto, já desmatado' },
      probability: 'Probabilidade', threshold: 'limiar', cells: 'células', loading: 'Carregando células…', hint: 'passe o mouse sobre uma célula para ver a probabilidade',
    },
    compare: { before: 'Antes', after: 'Depois', aria: 'Arraste para comparar' },
    graph: {
      hint: 'Passe o mouse sobre uma causa para ver suas ligações. Selecione um nó para mais contexto.', close: 'Fechar', eyebrow: 'Causa e consequência',
      nodes: [
        { id: 'pasture', label: 'Pastagem', facts: [
          { h: 'No modelo', text: 'Distância anual até a pastagem, 2000–2021, a partir do MapBiomas, nas duas áreas de estudo.' },
          { h: 'O que a tese encontrou', text: 'Na AOI1, nas células que a CNN detectou, a pastagem se aproximou ao longo de 22 anos, de cerca de 1,4 km para 0,5 km de distância. Na AOI2, as células não detectadas mostram a pastagem avançando de forma irregular e acelerada nos últimos cinco anos, um padrão que nenhum dos dois modelos captou.' },
        ] },
        { id: 'roads', label: 'Estradas', facts: [
          { h: 'No modelo', text: 'A única entrada que nunca muda: um único mapa da malha viária de 2011 (GRIP).' },
          { h: 'O que falta', text: 'A tese aponta essa como sua maior limitação. As estradas não oficiais são mais numerosas que as oficiais e costumam surgir antes do desmatamento, mas nenhuma base de dados gratuita as acompanha ano a ano. Uma camada anual de estradas é a melhoria mais promissora, e também a mais difícil.' },
        ] },
        { id: 'mining', label: 'Mineração', facts: [
          { h: 'No modelo', text: 'Só na AOI2, e por isso a entrada dela tem 67 bandas, contra 45 na AOI1.' },
          { h: 'O que a tese encontrou', text: 'A mineração se espalha onde há minério, não ao longo de uma frente. Isso ajuda a explicar por que o desmatamento na AOI2 é disperso e tão mais difícil de antecipar.' },
        ] },
        { id: 'fire', label: 'Fogo', facts: [
          { h: 'No modelo', text: 'Não foi usado. As cicatrizes de fogo do MapBiomas Fogo só foram analisadas depois do treinamento.' },
          { h: 'O que a tese encontrou', text: 'Na AOI1, 17,6% das células desmatadas que a CNN não detectou haviam queimado em 2020–2022, contra 3,5% das células que continuaram floresta: cinco vezes mais. Na AOI2, foram 20,0% contra 6,3%. O fogo é um sinal que os modelos não conseguiam ver, e incluí-lo é o próximo passo mais direto.' },
        ] },
        { id: 'clearing', label: 'Desmatamento', facts: [
          { h: 'No modelo', text: 'A distância até o desmatamento passado é, ela própria, uma entrada. Uma célula de 3 × 3 km conta como desmatada quando qualquer pixel dentro dela está desmatado. Os rótulos de 2022 treinaram os modelos; os de 2023 os testaram.' },
          { h: 'O que a tese encontrou', text: 'A CNN sinalizou células das quais o desmatamento vinha se aproximando de forma constante havia 22 anos. A CNN-LSTM sinalizou células já próximas, onde a aproximação acelerou recentemente. Os dois sinais apontaram células diferentes.' },
        ] },
        { id: 'territories', label: 'Terras Indígenas', facts: [
          { h: 'No modelo', text: 'Não são uma entrada. São o motivo pelo qual as previsões importam: a AOI1 fica a cerca de 7 km e a AOI2 a cerca de 3 km da Terra Indígena mais próxima.' },
          { h: 'Por que importa', text: 'Na fronteira, o conflito armado ligado a atividades ilegais torna o trabalho de campo perigoso (Mataveli et al., 2023). Em maior escala, um modelo que mostre para onde o desmatamento avança pode ajudar a decidir onde a fiscalização deve agir primeiro.' },
        ] },
      ],
      edges: [
        { from: 'pasture', to: 'clearing', label: 'causa de fundo e gatilho' },
        { from: 'roads', to: 'pasture', label: 'causa facilitadora' },
        { from: 'roads', to: 'mining', label: 'causa facilitadora' },
        { from: 'roads', to: 'clearing', label: 'causa facilitadora' },
        { from: 'mining', to: 'clearing', label: 'desmatamento disperso' },
        { from: 'fire', to: 'pasture', label: 'conclui a derrubada' },
        { from: 'pasture', to: 'fire', label: 'escapa para a floresta' },
        { from: 'clearing', to: 'territories', label: 'pressão e conflito' },
      ],
    },
    charts: {
      testMetrics: { title: 'Conjunto de teste · rótulos de 2022', sub: 'Todas as métricas em porcentagem', accuracy: 'Acurácia', precision: 'Precisão', recall: 'Revocação', f1: 'F1', foot: 'AUC / limiar de Youden: AOI1 CNN 0,989 / 0,484 · AOI1 CNN-LSTM 0,849 / 0,986 · AOI2 CNN 0,985 / 0,390 · AOI2 CNN-LSTM 0,990 / 0,730' },
      frontier: { title: 'Células recém-desmatadas detectadas em 2023', sub: 'Alta acurácia ainda pode deixar escapar a fronteira', accuracy: 'Acurácia geral', caught: 'Células novas detectadas' },
      profiles: { title: 'AOI1 · distância média até o desmatamento passado', sub: 'Células desmatadas em 2023, do primeiro ao último ano da janela de 22 anos', first: 'Primeiro ano', last: 'Último ano', cnn: 'CNN', lstm: 'CNN-LSTM', caught: 'Novas, detectadas', missed: 'Novas, não detectadas', change: 'Variação', unit: 'Distância em pixels de 30 m' },
      windows: { title: 'Células de fronteira detectadas por janela de treinamento', sub: 'Cada janela prevê o ano seguinte ao seu término', aoi1: 'AOI1 CNN', aoi2cnn: 'AOI2 CNN', aoi2lstm: 'AOI2 CNN-LSTM', foot: 'O modelo de 5 anos da AOI1, aplicado a 2023, detectou 0 de 25.', years: 'anos' },
      fire: { title: 'Células que queimaram em 2020–2022', sub: 'Células de fronteira não detectadas versus verdadeiros negativos', missed: 'Células novas não detectadas', negative: 'Verdadeiros negativos' },
    },
    bands: { choose: 'Escolha uma banda de distância', items: ['Desmatamento passado', 'Pastagem', 'Mineração', 'Estradas'], caption: 'Azul é distância zero; vermelho, a maior distância.' },
    patch: { title: 'Uma célula, um recorte', cell: 'célula de 3 × 3 km', patch: 'recorte de 35 × 35 pixels', bands: '45 ou 67 bandas de profundidade' },
    blocks: { train: 'Blocos de treinamento (80%)', test: 'Blocos de teste (20%)', caption: 'Blocos de 20 km mantêm as células vizinhas do mesmo lado da divisão.' },
    details: 'Detalhes',
  },

  home: {
    eyebrow: 'Pará, Brasil · uma previsão para a floresta',
    title: 'Onde será o próximo',
    titleEm: 'desmatamento na Amazônia?',
    lede: 'Um modelo de aprendizado de máquina lê 22 anos de dados públicos de satélite para antecipar o desmatamento no Pará. Este site mostra o que ele aprendeu e o que ainda deixa escapar.',
    explore: 'Explorar a pesquisa',
    doorsEyebrow: 'Dois caminhos',
    doorsTitle: 'Comece pela ideia ou comece pelo pipeline.',
    doorProject: { title: 'Conheça o projeto', text: 'A pressão sobre a floresta, os dados por trás do modelo e o que suas previsões realmente dizem.', caption: 'A história' },
    doorSystem: { title: 'Conheça o sistema', text: 'Acompanhe o caminho que vai das coleções públicas de satélite a uma previsão com um ano de antecedência.', caption: 'O pipeline' },
    band: { stat1: 'Acurácia de 0,95.', stat2: '64% do desmatamento novo detectado.', text: 'Este site explica essa diferença.', link: 'Ir para os resultados' },
    question: { eyebrow: 'O desafio central', text: 'Uma acurácia alta ainda pode deixar escapar os lugares onde a floresta está prestes a cair.', link: 'Veja o que os modelos aprenderam' },
  },

  project: {
    intro: { eyebrow: 'Uma floresta sob pressão · Pará, Brasil', title: 'Todo desmatamento começa', titleEm: 'em algum lugar.', lede: 'Acompanhe a conexão entre uma floresta viva e um modelo que sabe onde ela será desmatada em seguida.', enter: 'Entrar na história' },

    problem: {
      kicker: 'Capítulo um · O problema',
      title: 'Uma floresta sob pressão',
      intro: 'Não basta monitorar onde a floresta já foi perdida. É preciso entender os padrões por trás da expansão do desmatamento e onde ele acontecerá em seguida.',
      steps: [
        { kicker: 'Um sistema vivo', title: 'A Amazônia está perto de um ponto de não retorno', text: 'A floresta regula o clima, abriga biodiversidade e sustenta serviços ecossistêmicos. Ela se aproxima de um limiar crítico (Lovejoy & Nobre, 2019). Comunidades indígenas a chamam de lar, e o avanço da atividade humana ameaça seus territórios e modos de vida.', caption: 'Dossel intacto ao norte da Transamazônica, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Vetor 1', title: 'A pastagem chega', text: 'A pastagem é a principal causa de desmatamento na Amazônia brasileira (Barona et al., 2010). Ela ocupa a terra, a degrada e avança sobre a floresta vizinha. Os pecuaristas terminam o serviço com fogo e seguem para o próximo lote.', caption: 'Lotes de pastagem abertos na floresta a leste do Xingu, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Vetor 2', title: 'As estradas abrem caminho', text: 'O acesso torna viável todas as outras atividades. As estradas não oficiais são mais numerosas que as oficiais e costumam surgir antes do desmatamento. São a variável com maior poder preditivo e a mais difícil de capturar, porque os dados gratuitos não incluem estradas informais. O padrão de espinha de peixe abaixo é a assinatura dos ramais abertos a partir de uma rodovia.', caption: 'Ramais em espinha de peixe a partir da Transamazônica, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Vetor 3', title: 'A mineração marca a paisagem', text: 'A mineração segue os depósitos minerais e, por isso, produz um desmatamento disperso, e não uma frente contínua. Na segunda área de estudo, a mina de ferro de Carajás fica dentro de uma floresta protegida cercada por pastagens.', caption: 'A mina de Carajás, AOI2 · Sentinel-2, 2023' },
        { kicker: 'Vetor 4', title: 'O fogo termina o serviço', text: 'O fogo conclui a abertura de áreas para pastagem. Ele também escapa para a floresta em pé e a degrada antes que ela seja classificada como desmatada. Os modelos desta tese nunca receberam o fogo como entrada. Guarde isso para os resultados.', caption: 'Cicatrizes de queimadas de 2023 na fronteira da pastagem, AOI2 · Sentinel-2 com MapBiomas Fogo, 2023' },
      ],
      living: { eyebrow: 'O mapa vivo', title: 'Veja 24 anos passarem', text: 'Todo ano, o MapBiomas classifica o Brasil inteiro a partir de imagens Landsat. Estas são as duas áreas de estudo, de 150 × 150 km cada, de 2000 a 2023. Aperte play ou arraste o ano. Essa sequência anual é exatamente o que os modelos leem.' },
      graph: { eyebrow: 'Causas e consequências', title: 'Uma teia de vetores, não uma força única', text: 'Pastagem, estradas, mineração e fogo se impulsionam mutuamente. Passe o mouse sobre uma causa para seguir suas ligações e selecione um nó para ler como ele entra no modelo.' },
      field: { eyebrow: 'SIG e trabalho de campo', title: 'O satélite aponta, o campo confirma', text: 'As fronteiras ativas são remotas, e visitá-las pode ser perigoso. Os satélites veem a região inteira todos os anos, e assim um modelo pode indicar aonde as equipes de campo devem ir primeiro.' },
    },

    idea: {
      kicker: 'Capítulo dois · A ideia',
      title: 'De recursos públicos a uma ferramenta',
      intro: 'Um modelo pode aprender a forma da atividade humana ao longo do tempo e usá-la para apontar a próxima fronteira.',
      strip: ['Dados públicos que o Brasil já produz, todos os anos.', 'Transformados em imagens de quão perto está a atividade humana.', 'Lidos por um modelo que prevê o desmatamento do ano seguinte, célula por célula.'],
      stripNote: 'Fácil de usar com Google Earth Engine e Colab, e reprodutível para qualquer polígono mudando apenas duas linhas.',
      goal: { eyebrow: 'O objetivo final', title: 'Entender como o desmatamento se move.', text: 'Conectar a atividade humana visível por satélite, como pastagem, estradas, mineração, fogo e, no futuro, cultivos como café ou soja, às áreas de floresta que podem ser as próximas ameaçadas, e entender os padrões por trás delas. A fiscalização poderia ser priorizada antes que o desmatamento comece, os vetores regionais poderiam ser avaliados e as Terras Indígenas em maior risco, identificadas.', caption: 'Estradas, pastagem e floresta convergindo, AOI1.' },
      stands: {
        eyebrow: 'Onde o modelo está hoje', title: 'Ele encontra a direção. Ainda não consegue apontar a célula.',
        stat1: '0,82 – 0,96', stat1Label: 'de acurácia geral nos quatro modelos', stat2: '13 – 64%', stat2Label: 'das células recém-desmatadas de fato detectadas',
        works: { eyebrow: 'O que funciona', title: 'Ele localiza a fronteira.', text: 'Na AOI1, dominada pela pastagem, os falsos alarmes da CNN-LSTM não são aleatórios. Eles se concentram onde a distância até a pastagem e até o desmatamento passado é pequena e encolhe rápido. O modelo identifica a direção da fronteira e as zonas de expansão.' },
        missing: { eyebrow: 'O que falta', title: 'Ele não consegue escolher a célula.', text: 'Ele não consegue isolar quais células de 3 × 3 km dentro dessas zonas serão desmatadas. Detecta de 32 a 64% das células recém-desmatadas na AOI1 e apenas de 13 a 17% na fragmentada AOI2. Uma acurácia de 0,95 pode conviver com a detecção de só 13% do desmatamento novo.' },
        diagram: { cleared: 'Já desmatado', zone: 'Para onde o modelo aponta', next: 'Desmatado no ano seguinte', caption: 'Fronteira estilizada. O modelo pinta a zona à frente do desmatamento, não a célula exata que cai em seguida.' },
      },
      timeline: { title: 'Como o projeto evoluiu', items: ['Tabelas de distâncias por célula, exportadas do Earth Engine.', 'Protótipo com autoencoder e XGBoost, cerca de 60% de acurácia. Abandonado.', 'Reconstruído como rasters multibanda de distância lidos por uma CNN ResNet-18.', 'Uma segunda área de estudo, fragmentada, e uma CNN-LSTM que lê os anos em ordem.', 'Diagnósticos: perfis de distância, testes de janela de treinamento e análise de fogo.'] },
      quote: { text: 'Estudos anteriores relatam acurácia. Este pergunta: das células desmatadas no ano seguinte, quantas nós sinalizamos?', cite: 'Em comparação com Mataveli et al. (2022), Silva et al. (2020) e Ball et al. (2022)' },
    },

    data: {
      kicker: 'Capítulo três · Os dados',
      title: 'Duas paisagens, uma mesma grade',
      intro: 'Mapas públicos baseados em Landsat se tornam superfícies de distância: cada pixel sabe a que distância está da atividade humana.',
      overviewCaption: 'As duas áreas de estudo dentro da Amazônia Legal. Floresta em verde, área desmatada em marrom.',
      areas: [
        { name: 'AOI1', tag: 'Fronteira contínua de pastagem ao longo do Xingu', facts: ['Cerca de 7 km da Terra Indígena mais próxima', 'O desmatamento avança como uma frente contínua', 'Cerca de 70% das células já desmatadas', '2.642 células · 45 bandas'] },
        { name: 'AOI2', tag: 'Desmatamento fragmentado e mineração ativa no entorno de Carajás', facts: ['Cerca de 3 km da Terra Indígena mais próxima', 'Desmatamento disperso, sem rios navegáveis e com mais monitoramento', 'Cerca de 60% das células já desmatadas', '2.640 células · 67 bandas'] },
      ],
      recipe: {
        eyebrow: 'A receita', title: 'Como um mapa vira um número',
        steps: [
          { kicker: 'Passo 1', title: 'Comece com uma classificação anual', text: 'O fluxo começa com a classificação anual de cobertura do solo do MapBiomas: floresta, pastagem, agricultura, mineração, água, área urbana. Um mapa por ano, com pixels de 30 m.', caption: 'Classificação do MapBiomas para a AOI2, 2022' },
          { kicker: 'Passo 2', title: 'Mantenha só a atividade', text: 'Cada mapa é reduzido a uma máscara binária de uma variável: 1 onde a atividade existe, 0 no restante. Aqui, a pastagem no ano 2000.', caption: 'Máscara de pastagem da AOI2, 2000' },
          { kicker: 'Passo 3', title: 'Meça a proximidade', text: 'Uma transformada de distância euclidiana atribui a cada pixel sua distância até o pixel de atividade mais próximo. Azul significa distância zero; vermelho, a maior distância. Uma célula com a pastagem se aproximando vê sua área azul crescer ano após ano.', caption: 'Distância até a pastagem, AOI2, 2000' },
          { kicker: 'Passo 4', title: 'Empilhe anos e variáveis', text: 'Repita para cada ano e cada variável e empilhe as bandas em uma única imagem: 22 anos de distância até o desmatamento, 22 de pastagem, 22 de mineração na AOI2, mais uma banda estática de estradas. São 45 bandas na AOI1 e 67 na AOI2.', caption: 'As quatro variáveis, empilhadas' },
          { kicker: 'Passo 5', title: 'Estenda uma grade sobre a paisagem', text: 'Uma grade de 3 × 3 km cobre cada área. Uma célula recebe rótulo 1 se ao menos um pixel dentro dela foi classificado como desmatado naquele ano. Os rótulos de 2022 treinam os modelos; os de 2023 testam se eles conseguem enxergar um ano à frente.', caption: 'Células observadas, AOI1' },
        ],
      },
      compare: { eyebrow: 'Verdade de campo', title: 'O que a classificação enxerga', text: 'Arraste para comparar a imagem de satélite da AOI2 com a classificação do MapBiomas usada para treinar o modelo. A pastagem aparece em amarelo-claro, a floresta em verde e a mina de Carajás em vermelho.', before: 'Sentinel-2 · 2023', after: 'MapBiomas · 2022' },
      bands: { eyebrow: 'Quatro variáveis', title: 'As bandas de distância', text: 'Cada variável gera uma imagem de distância por ano. A mineração existe só na AOI2. As estradas são um único retrato de 2011, repetido.' },
      datasets: { eyebrow: 'Fontes', title: 'Conjuntos de dados usados', rows: [['Desmatamento passado', 'MapBiomas Coleção 10 · 2000–2021 · anual'], ['Pastagem', 'MapBiomas Coleção 9, qualidade de pastagem · 2000–2021 · anual'], ['Mineração', 'MapBiomas Coleção 10.1, classe 30 · 2000–2021 · apenas AOI2'], ['Estradas', 'GRIP4 (Meijer et al., 2018) · retrato estático de 2011'], ['Rótulos', 'MapBiomas Coleção 10 · 2022 para treinar, 2023 para avaliar · binário por célula'], ['Cicatrizes de fogo', 'MapBiomas Fogo Coleção 4 · 2001–2022 · apenas diagnóstico']] },
      roads: { title: 'Estradas informais novas são invisíveis para o modelo.', text: 'A única camada de estradas disponível é um retrato de 2011. Ela não consegue capturar a rede de acesso em constante mudança que tantas vezes precede o desmatamento.', caption: 'Estradas do GRIP4 sobre a cobertura do solo da AOI1, 2022.' },
    },

    methods: {
      kicker: 'Capítulo quatro · Os métodos',
      title: 'Dois modelos, duas formas de ler o tempo',
      intro: 'Os mesmos rasters de distância, as mesmas células, a mesma divisão. Um modelo lê os 22 anos como uma pilha única; o outro os acompanha em ordem. Cada um aprendeu uma coisa diferente.',
      patch: { eyebrow: 'A entrada', title: '35 × 35 pixels, 45 ou 67 bandas de profundidade', text: 'Cada célula da grade é classificada a partir de um recorte feito ao seu redor e redimensionado para 35 × 35 pixels. As distâncias brutas não são normalizadas: 0 significa que a atividade já está ali, 200 que está longe, e esse significado absoluto importa.' },
      models: [
        { eyebrow: 'Modelo A · CNN', question: 'Quanto a atividade humana se aproximou desta célula em 22 anos?', flow: ['recorte 35 × 35', 'conv 7 × 7', '4 grupos residuais', 'pooling médio', '1 · sigmoide'], details: 'ResNet-18 treinada do zero; os pesos do ImageNet são irrelevantes para rasters de distância. Entropia cruzada binária, Adam a 1e-4, lote 8, 10 épocas. Ela lê os 22 anos como uma pilha única, então 2000 e 2021 são tratados de forma idêntica.', figure: '/figures/fig_arch_cnn.png' },
        { eyebrow: 'Modelo B · CNN-LSTM', question: 'Com que velocidade a atividade humana está se aproximando agora?', flow: ['22 retratos anuais', 'ResNet-18 compartilhada', 'LSTM de 2 camadas', 'atenção temporal', '1 · sigmoide'], details: 'Os mesmos dados reorganizados em 22 retratos anuais: 3 bandas por passo na AOI1, 4 na AOI2, com a banda de estradas repetida a cada ano. Uma ResNet-18 compartilhada extrai 512 características por ano; uma LSTM de duas camadas (128 unidades ocultas, dropout 0,3) as lê em ordem; a atenção pondera os anos; um classificador 128 → 64 → 1 decide. Ela consegue aprender que a distância até a pastagem vem encolhendo de forma constante.', figure: '/figures/fig_arch_cnn_lstm.png' },
      ],
      split: { eyebrow: 'Teste honesto', title: 'Mantenha as células vizinhas juntas', text: 'As células são agrupadas em blocos de 20 km; 80% dos blocos servem ao treinamento e 20% ao teste. Uma divisão aleatória inflaria a acurácia, porque células adjacentes são quase idênticas e o modelo simplesmente decoraria as vizinhas.' },
      cutoff: { eyebrow: 'Escolhendo o ponto de corte', title: 'J de Youden na curva ROC de teste', text: 'O limiar que melhor separa as classes no conjunto de teste de 2022 é mantido e aplicado à previsão de 2023, como manda a prática padrão (Ferri et al., 2019). Note como o corte da CNN-LSTM na AOI1 é extremo.', captions: ['AOI1 CNN · limiar 0,484', 'AOI1 CNN-LSTM · limiar 0,986', 'AOI2 CNN · limiar 0,390', 'AOI2 CNN-LSTM · limiar 0,730'] },
      signals: { eyebrow: 'O que cada modelo aprendeu', title: 'Distância acumulada versus aceleração recente', text: 'Os diagnósticos traçam, ano a ano, a distância média até o desmatamento passado para as células novas que cada modelo detectou e para as que deixou escapar. Os dois modelos detectaram grupos quase opostos: o que a CNN encontrou longe e convergindo, a CNN-LSTM deixou passar; e as células próximas e em aceleração que a CNN-LSTM encontrou foram justamente as que a CNN perdeu.', cnn: { title: 'A CNN aprendeu o quanto o desmatamento já havia avançado', text: 'Ela vê os 22 anos como uma única pilha de bandas, então 2000 e 2021 têm o mesmo peso. As células novas que ela detectou começaram longe do desmatamento, a 106 pixels em média em 2000, e reduziram essa distância para 20 até 2021: uma convergência longa e constante, sem aceleração no final.', stat: '−86', statLabel: 'pixels de convergência em 22 anos nas células que a CNN detectou' }, lstm: { title: 'A CNN-LSTM aprendeu com que velocidade ele avançava', text: 'Ela lê os anos em ordem, carrega uma memória adiante e dá mais peso aos anos que importam. As células novas que ela detectou já estavam perto e se aproximavam cada vez mais rápido no final: a convergência acelerou de 0,82 para 1,04 pixel por ano nos últimos cinco anos, o único grupo em aceleração na AOI1.', stat: '0,82 → 1,04', statLabel: 'pixels por ano, primeiros cinco anos versus últimos cinco, nas células que a CNN-LSTM detectou' } },
      why: { eyebrow: 'Por que a CNN-LSTM se saiu melhor', title: 'Uma fronteira é uma taxa, não uma distância', items: ['O desmatamento novo na AOI1 acontece onde a pastagem e o desmatamento passado já estão perto e se aproximam rápido. Um modelo sequencial consegue representar “a distância caiu bruscamente nos últimos anos depois de um período estável”. Uma pilha única não consegue, e por isso a CNN-LSTM detectou 16 das 25 células novas, contra 8 da CNN.', 'Seus 305 falsos alarmes não são ruído. Eles acompanham a borda da área desmatada ao longo do corredor do rio e do aglomerado no canto superior direito, exatamente onde a CNN também havia falhado no desmatamento persistente. O modelo encontrou a direção e as zonas de expansão, mesmo onde não conseguiu apontar a célula.', 'O preço foi a acurácia, que caiu de 0,95 para 0,82, e as células de convergência lenta que a CNN encontrou e a CNN-LSTM ignorou. Os dois sinais são mutuamente excludentes na AOI1 e fracos demais na AOI2. Por isso a próxima arquitetura deve ver, ao mesmo tempo, as distâncias brutas e a variação ano a ano.'], more: 'O tamanho do recorte, as duas arquiteturas, a divisão espacial em blocos e a escolha do limiar estão documentados na página do sistema.', link: 'Como os modelos são construídos e testados' },
    },

    results: {
      kicker: 'Capítulo cinco · Os resultados',
      title: 'O que os modelos aprenderam',
      intro: 'Os dois modelos aprendem padrões relevantes. A pergunta decisiva é se eles detectam as células recém-desmatadas na fronteira.',
      steps: [
        { kicker: 'Primeiro olhar', title: 'A acurácia é alta em toda parte', text: 'No conjunto de teste de 2022, a acurácia vai de 0,83 a 0,96, e precisão, revocação e F1 acompanham. Pela régua habitual, os quatro modelos funcionam.', visual: { kind: 'chart', chart: 'testMetrics' } },
        { kicker: 'Segundo olhar', title: '…mas a maior parte do desmatamento novo passa despercebida', text: 'Faça uma pergunta mais difícil: das células que eram floresta em 2022 e foram desmatadas em 2023, quantas o modelo sinalizou? Na AOI1, 32% para a CNN e 64% para a CNN-LSTM. Na AOI2, 13% e 17%. A acurácia geral esconde essa lacuna na fronteira.', visual: { kind: 'chart', chart: 'frontier' } },
        { kicker: 'Lendo o mapa', title: 'Seis desfechos por célula', text: 'Este é o mapa da CNN-LSTM para a AOI1. Quando a verdade de 2023 é conhecida, cada célula de 3 × 3 km cai em um de seis desfechos. Passe o mouse sobre a legenda para isolar uma classe. A maior parte do mapa é amarela e preta: desmatamento que já existia e floresta que o modelo corretamente não sinalizou.', visual: { kind: 'map', aoi: 1, model: 'lstm' } },
        { kicker: 'O que todos acertam', title: 'A paisagem consolidada', text: 'O desmatamento antigo é fácil. A CNN-LSTM rotula corretamente 1.741 células como já desmatadas e não sinaliza 435 células de floresta. A CNN simples faz essa parte ainda melhor, com 1.810 e 693. Nenhum desses números localiza a próxima fronteira.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'persistent_predicted' } },
        { kicker: 'A fronteira', title: 'Onde ela exagera', text: 'Marrom é falso alarme: floresta que o modelo esperava ver cair. A CNN-LSTM gera 305 deles, contra 47 da CNN. Mas veja onde eles estão. Não estão espalhados: acompanham a borda da área desmatada ao longo do corredor do rio e do aglomerado no canto superior direito.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'false_positive' } },
        { kicker: 'A fronteira', title: 'O que ela detecta', text: 'Verde é desmatamento novo sinalizado com um ano de antecedência: 16 das 25 células desmatadas em 2023, enquanto a CNN detectou 8. Dobrar a detecção na fronteira custou acurácia, que caiu de 0,95 para 0,82 por causa desses falsos alarmes.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'new_caught' } },
        { kicker: 'A fronteira', title: 'O que ainda escapa', text: 'Vermelho é desmatamento novo que ninguém sinalizou: 9 células. Elas ficam logo ao lado das marrons. O modelo percebe que a borda está prestes a se mover, mas não sabe dizer qual célula vizinha será a próxima.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'new_missed' } },
        { kicker: 'Segunda área', title: 'Um tipo diferente de fronteira', text: 'Agora a AOI2. Mesmo modelo, mesmo treinamento, e o mapa silencia: 55 falsos alarmes e só 4 das 23 células novas detectadas. Não se trata de um modelo pior, mas de uma paisagem diferente, com outros padrões de desmatamento. A AOI2 não tem rios navegáveis, fica a 3 km de uma Terra Indígena monitorada, e seu desmatamento é disperso em torno de minas e pequenos lotes. A mineração avança onde há minério, não onde terminou a última pastagem, então não existe uma frente contínua para o modelo seguir. A pastagem também se expande com mais cautela, o que torna o desmatamento menos previsível à vista. Na AOI1, a pastagem cresce naturalmente para as células vizinhas; aqui, na AOI2, está o verdadeiro desafio da previsão.', visual: { kind: 'map', aoi: 2, model: 'lstm', highlight: 'new_caught' } },
        { kicker: 'Segunda área', title: 'Um sinal fraco demais para separar', text: 'Os diagnósticos explicam o silêncio. Na AOI2, todos os grupos de células convergem para o desmatamento muito mais devagar que na AOI1: a variação anual da distância é uma fração das taxas da AOI1, e é irregular em vez de constante. As células vermelhas de fato se aproximam da pastagem e do desmatamento passado mais rápido que a floresta intocada ao redor, mas a diferença é pequena demais para que qualquer uma das arquiteturas a separe com confiança. As poucas células marrons continuam coladas à borda desmatada, e as vermelhas ficam logo ao lado: o modelo percebe um avanço que ainda não consegue resolver.', visual: { kind: 'map', aoi: 2, model: 'lstm', highlight: 'new_missed' } },
        { kicker: 'A entrada que faltou', title: 'O sinal que os modelos nunca viram', text: 'As células de fronteira não detectadas queimaram cerca de cinco vezes mais que os verdadeiros negativos nos três anos anteriores. O fogo nunca foi uma entrada. A informação necessária para melhorar a previsão na fronteira já está nos dados públicos.', visual: { kind: 'chart', chart: 'fire' } },
      ],
      slider: { eyebrow: 'Observado vs previsto', title: 'O modelo viu isso chegando?', text: 'A metade esquerda mostra o que de fato aconteceu em 2023; a direita, o que o modelo previu um ano antes. O terracota marca o desmatamento novo dos dois lados. Arraste a alça, troque de área e de modelo e passe o mouse sobre qualquer célula para ver sua probabilidade.' },
      variables: { title: 'O que cada variável fez', items: ['Pastagem · AOI1: o sinal mais forte, convergindo até 16 pixels por ano em direção às células persistentes.', 'Mineração · AOI2: importa para o desmatamento consolidado, não para as células novas da fronteira.', 'Estradas: um único retrato de 2011, portanto nenhum sinal temporal.'] },
      next: { title: 'O que vem a seguir', items: ['Adicionar as cicatrizes de fogo como preditor: o passo mais direto e viável.', 'Adicionar estradas informais dinâmicas: o passo mais promissor, e tecnicamente o mais difícil.', 'Uma arquitetura que veja tanto as distâncias brutas quanto a variação ano a ano, para pesar convergência e aceleração juntas.'], more: 'E também: diagnosticar os perfis dos falsos alarmes e das células não detectadas, e escalar para mais áreas, especialmente no entorno de Terras Indígenas.' },
      live: { eyebrow: 'Fase 2 · previsão interativa', title: 'Executar o modelo ao vivo', text: 'Em uma segunda fase, os modelos serão executados em um servidor e pintarão as previsões célula por célula para qualquer janela treinada. Até lá, os controles aparecem desativados.', area: 'Área', window: 'Janela', model: 'Modelo', run: 'Executar modelo' },
    },
    closing: { text: 'Trabalho de campo custa caro.', strong: 'A previsão pode ajudar a direcionar a atenção.', link: 'Seguir para o sistema' },
  },

  system: {
    intro: { eyebrow: 'O pipeline · do pixel à previsão', title: 'Quatro etapas.', titleEm: 'Uma fronteira em movimento.', lede: 'Coleções abertas de satélite se tornam evidência espacial e, depois, um mapa do que pode vir a seguir. Selecione uma etapa para ver como ela funciona.' },
    journey: { eyebrow: 'O pipeline da pesquisa', title: 'Do sinal bruto ao alerta útil', text: 'Quatro passos transformam observações abertas de satélite em uma previsão por célula com um ano de antecedência. Tudo é executado no Google Earth Engine e no Colab.', labels: ['Coletar', 'Processar', 'Treinar', 'Visualizar'], open: 'Abrir detalhes', step: 'Etapa', receives: 'Recebe', inside: 'Por dentro', handsOver: 'Entrega', from: 'de', to: 'para', backTo: 'Voltar para' },
    nodes: [
      { title: 'Coleta de dados', subtitle: 'Google Earth Engine · API Python', role: 'Reúne o que a ação humana fez com a floresta, ano a ano.', receives: 'Uma área e um intervalo de anos', does: ['Obtém os mapas anuais do MapBiomas de desmatamento, pastagem e mineração', 'Acrescenta a malha viária (GRIP4)', 'Recorta tudo para a área de 150 × 150 km'], hands: 'Um mapa por atividade e por ano, 2000–2021', note: 'Troque o polígono e os anos, e o mesmo código funciona em qualquer lugar do Brasil.' },
      { title: 'Processamento de dados', subtitle: 'Grade · binarização · distância · empilhamento', role: 'Transforma mapas de onde as coisas estão em mapas de quão perto elas estão.', receives: 'Um mapa por atividade e por ano', does: ['Divide a área em 2.642 células de 3 × 3 km', 'Mede, para cada pixel, a distância até o desmatamento, a pastagem, a mina e a estrada mais próximos', 'Empilha todos os anos em uma única imagem e marca cada célula como desmatada ou não'], hands: 'Uma imagem de 45 camadas e um rótulo por célula', note: 'A AOI2 tem 67 camadas, porque acrescenta 22 anos de mineração.' },
      { title: 'Treinamento do modelo', subtitle: 'PyTorch · Colab', role: 'Aprende como é a aproximação do desmatamento antes que ele chegue.', receives: 'A imagem de 45 camadas e os rótulos', does: ['Recorta cada célula em um pequeno recorte de 35 × 35', 'Reserva blocos inteiros de 20 km para o teste, de modo que o modelo seja avaliado em lugares que nunca viu', 'Treina dois leitores: a CNN vê todos os anos de uma vez; a CNN-LSTM os lê em ordem'], hands: 'Uma probabilidade de desmatamento para cada célula', note: 'Um ponto de corte transforma cada probabilidade em sim ou não.' },
      { title: 'Visualização e diagnóstico', subtitle: 'Mapas · perfis · fogo · janelas', role: 'Confronta as previsões com o que de fato aconteceu e pergunta por quê.', receives: 'As previsões e o desmatamento real de 2023', does: ['Classifica cada célula em um de seis desfechos e os mapeia', 'Compara como o desmatamento se aproximou das células detectadas e das não detectadas', 'Verifica o histórico de fogo das células que os modelos não detectaram'], hands: 'Mapas, e o que o modelo deve aprender em seguida', note: 'A análise de fogo encontrou o sinal que faltava aos modelos. Isso volta para a etapa Coletar como a próxima variável a incluir.' },
    ],
    training: { eyebrow: 'Detalhes do treinamento', title: 'Como os modelos são construídos e testados', intro: 'O recorte de entrada, as duas arquiteturas, a divisão espacial e o ponto de corte: tudo de que os resultados dependem, mas de que a história não precisa.' },
    flow: { eyebrow: 'Como desenhado na tese', title: 'O pipeline em uma só imagem', text: 'Coleta de dados, processamento espacial, treinamento do modelo e diagnóstico reunidos em um fluxo de trabalho reutilizável.', caption: 'Fluxograma da tese.' },
    reproduce: { eyebrow: 'Pesquisa aberta', title: 'Três passos dos dados ao diagnóstico', repo: 'Abrir o repositório', steps: [{ tag: 'Coletar', title: 'Coletar', text: 'Execute o pipeline do Earth Engine para o seu polígono e os seus anos.', link: 'Classe do pipeline' }, { tag: 'Treinar', title: 'Treinar', text: 'Treine qualquer um dos dois modelos no GeoTIFF exportado usando a classe do pipeline.', link: 'Código dos modelos' }, { tag: 'Visualizar', title: 'Visualizar', text: 'Explore os mapas de previsão, os diagnósticos por variável e a análise de fogo.', link: 'Ferramentas de diagnóstico' }], note: 'O pipeline pode ser reutilizado em qualquer área, bastando mudar o polígono e os anos.' },
  },
}
