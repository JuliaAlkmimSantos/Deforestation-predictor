import type { Dict } from './types'

export const en: Dict = {
  meta: {
    title: 'Where will the Amazon be cleared next? · Deforestation Predictor',
    description: 'A visual walkthrough of an undergraduate thesis that trains machine learning models on 22 years of public satellite data to anticipate deforestation in Pará, Brazil.',
  },
  nav: { home: 'Home', project: 'The project', system: 'The system', thesis: 'Thesis PDF', github: 'GitHub', switchTo: 'PT', chapters: ['Problem', 'Idea', 'Data', 'Methods', 'Results'] },
  footer: { by: 'An undergrad thesis by', code: 'Code on GitHub', thesis: 'Read the thesis', linkedin: 'LinkedIn', data: 'Data: MapBiomas · INPE · GRIP4 · Copernicus Sentinel-2 · Google Earth Engine' },

  ui: {
    scrubber: {
      play: 'Play', pause: 'Pause', area: 'Study area', source: 'MapBiomas Collection 10', resolution: '30 m pixels',
      legend: { forest: 'Forest', pasture: 'Pasture', farming: 'Agriculture', water: 'Water', urbanMining: 'Urban · mining' },
      note: { 2000: 'Start of the model’s memory.', 2004: 'Peak clearing years in the Brazilian Amazon.', 2011: 'Year of the only road snapshot the model sees.', 2016: 'Belo Monte reservoir fills on the Xingu (AOI1).', 2022: 'Labels used to train the models.', 2023: 'The year the models try to predict.' },
    },
    cellmap: {
      area: 'Study area', model: 'Model', observed: 'Observed', predicted: 'Predicted', compare: 'Observed vs predicted', evaluate: 'Six outcomes',
      outcomes: { persistent_predicted: 'Persistent clearing, predicted', new_caught: 'New clearing, caught', new_missed: 'New clearing, missed', persistent_missed: 'Persistent clearing, missed', false_positive: 'False alarm', true_negative: 'Forest, correctly left alone' },
      layers: { forest: 'Forest', cleared: 'Cleared before 2023', newClearing: 'Cleared in 2023', predictedNew: 'predicted new clearing', predictedPersistent: 'Predicted, already cleared' },
      probability: 'Probability', threshold: 'threshold', cells: 'cells', loading: 'Loading cells…', hint: 'hover a cell for its probability',
    },
    compare: { before: 'Before', after: 'After', aria: 'Drag to compare' },
    graph: {
      hint: 'Hover a cause to trace its links. Select any node for context.', close: 'Close', eyebrow: 'Cause and consequence',
      nodes: [
        { id: 'pasture', label: 'Pasture', facts: [
          { h: 'In the model', text: 'Yearly distance to pasture, 2000–2021, from MapBiomas, in both study areas.' },
          { h: 'What the thesis found', text: 'In AOI1, the cells the CNN caught had pasture closing in over 22 years, from about 1.4 km to 0.5 km away. In AOI2, the missed cells show pasture speeding up irregularly in the last five years, a pattern neither model picked up.' },
        ] },
        { id: 'roads', label: 'Roads', facts: [
          { h: 'In the model', text: 'The only input that never changes: a single 2011 map of the road network (GRIP).' },
          { h: 'What is missing', text: 'The thesis names this its biggest limitation. Unofficial roads outnumber official ones and usually appear before the clearing, but no free dataset tracks them year by year. A yearly road layer is the most promising, and hardest, improvement.' },
        ] },
        { id: 'mining', label: 'Mining', facts: [
          { h: 'In the model', text: 'Only in AOI2, which is why its input has 67 bands against 45 in AOI1.' },
          { h: 'What the thesis found', text: 'Mining spreads where the minerals are, not along a frontier. That is part of why clearing in AOI2 is scattered and so much harder to anticipate.' },
        ] },
        { id: 'fire', label: 'Fire', facts: [
          { h: 'In the model', text: 'Not used. Fire scars from MapBiomas Fire were only analysed after training.' },
          { h: 'What the thesis found', text: 'In AOI1, 17.6% of the cleared cells the CNN missed had burned in 2020–2022, against 3.5% of cells that stayed forest: five times as often. In AOI2, it was 20.0% against 6.3%. Fire is a signal the models could not see, and adding it is the most direct next step.' },
        ] },
        { id: 'clearing', label: 'Forest clearing', facts: [
          { h: 'In the model', text: 'Distance to past clearing is itself an input. A 3 × 3 km cell counts as cleared when any pixel inside it is. Labels from 2022 trained the models; 2023 tested them.' },
          { h: 'What the thesis found', text: 'The CNN flagged cells that clearing had approached steadily for 22 years. The CNN-LSTM flagged cells already close, where the approach sped up recently. The two signals picked out different cells.' },
        ] },
        { id: 'territories', label: 'Indigenous territories', facts: [
          { h: 'In the model', text: 'Not an input. They are the reason the predictions matter: AOI1 lies about 7 km and AOI2 about 3 km from the nearest territory.' },
          { h: 'Why it matters', text: 'At the frontier, armed conflict from illegal activity makes fieldwork dangerous (Mataveli et al., 2023). Scaled up, a model that shows where clearing is heading could help decide where enforcement acts first.' },
        ] },
      ],
      edges: [
        { from: 'pasture', to: 'clearing', label: 'standing and triggering cause' },
        { from: 'roads', to: 'pasture', label: 'enabling cause' },
        { from: 'roads', to: 'mining', label: 'enabling cause' },
        { from: 'roads', to: 'clearing', label: 'enabling cause' },
        { from: 'mining', to: 'clearing', label: 'scattered clearing' },
        { from: 'fire', to: 'pasture', label: 'finishes the clearing' },
        { from: 'pasture', to: 'fire', label: 'escapes into forest' },
        { from: 'clearing', to: 'territories', label: 'pressure and conflict' },
      ],
    },
    charts: {
      testMetrics: { title: 'Test set · 2022 labels', sub: 'All metrics in percent', accuracy: 'Accuracy', precision: 'Precision', recall: 'Recall', f1: 'F1', foot: 'AUC / Youden threshold: AOI1 CNN 0.989 / 0.484 · AOI1 CNN-LSTM 0.849 / 0.986 · AOI2 CNN 0.985 / 0.390 · AOI2 CNN-LSTM 0.990 / 0.730' },
      frontier: { title: 'Newly cleared cells caught in 2023', sub: 'High accuracy can still miss the frontier', accuracy: 'Overall accuracy', caught: 'New cells caught' },
      profiles: { title: 'AOI1 · average distance to past deforestation', sub: 'New cells cleared in 2023, from the first year of the 22-year window to the last', first: 'First year', last: 'Last year', cnn: 'CNN', lstm: 'CNN-LSTM', caught: 'New, caught', missed: 'New, missed', change: 'Change', unit: 'Distance in 30 m pixels' },
      windows: { title: 'Frontier cells caught by training window', sub: 'Each window predicts the year after it ends', aoi1: 'AOI1 CNN', aoi2cnn: 'AOI2 CNN', aoi2lstm: 'AOI2 CNN-LSTM', foot: 'The AOI1 5-year model applied to 2023 caught 0 of 25.', years: 'years' },
      fire: { title: 'Cells that burned in 2020–2022', sub: 'Missed frontier cells against true negatives', missed: 'New cells missed', negative: 'True negatives' },
    },
    bands: { choose: 'Choose a distance band', items: ['Past deforestation', 'Pasture', 'Mining', 'Roads'], caption: 'Blue is zero distance; red is the farthest.' },
    patch: { title: 'One cell, one patch', cell: '3 × 3 km cell', patch: '35 × 35 pixel patch', bands: '45 or 67 bands deep' },
    blocks: { train: 'Training blocks (80%)', test: 'Test blocks (20%)', caption: '20 km blocks keep neighbouring cells on the same side of the split.' },
    details: 'Details',
  },

  home: {
    eyebrow: 'Pará, Brazil · a forest forecast',
    title: 'Where will the Amazon be',
    titleEm: 'cleared next?',
    lede: 'A machine-learning model reads 22 years of public satellite data to anticipate deforestation in Pará, Brazil. This site walks through what it learned, and what it still misses.',
    explore: 'Explore the research',
    doorsEyebrow: 'Two ways in',
    doorsTitle: 'Start with the idea, or start with the pipeline.',
    doorProject: { title: 'Get to know the project', text: 'The pressure on the forest, the data behind the model, and what its predictions really tell us.', caption: 'The story' },
    doorSystem: { title: 'Get to know the system', text: 'Follow the path from public satellite collections to a one-year-ahead forecast.', caption: 'The pipeline' },
    band: { stat1: '0.95 accuracy.', stat2: '64% of new clearing caught.', text: 'This site explains that gap.', link: 'Jump to the results' },
    question: { eyebrow: 'The central challenge', text: 'High accuracy can still miss the places where the forest is about to fall.', link: 'See what the models learned' },
  },

  project: {
    intro: { eyebrow: 'A forest under pressure · Pará, Brazil', title: 'Every clearing begins', titleEm: 'somewhere.', lede: 'Follow the connection between a living forest and a model that knows where it will be cleared next.', enter: 'Enter the story' },

    problem: {
      kicker: 'Chapter one · The problem',
      title: 'A forest under pressure',
      intro: 'It is not enough to monitor where forest has already been lost. We need to understand the patterns behind how clearing expands, and where it will happen next.',
      steps: [
        { kicker: 'A living system', title: 'The Amazon is near a tipping point', text: 'The forest regulates climate, holds biodiversity and sustains ecosystem services. It is approaching a critical threshold (Lovejoy & Nobre, 2019). Indigenous communities call it home, and advancing human activity threatens their territories and ways of life.', caption: 'Intact canopy north of the Transamazônica, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Driver 1', title: 'Pasture arrives', text: 'Pasture is the dominant cause of clearing in the Brazilian Amazon (Barona et al., 2010). It occupies land, degrades it, and pushes into the adjacent forest. Ranchers finish the job with fire and move on to the next lot.', caption: 'Pasture lots cut into forest east of the Xingu, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Driver 2', title: 'Roads open the way', text: 'Access makes every other activity feasible. Unofficial roads outnumber official ones and usually appear before the clearing. They are the variable with the highest predictive power and the hardest to capture, because free data does not include informal roads. The fishbone pattern below is the signature of side roads cut off a highway.', caption: 'Fishbone side roads off the Transamazônica, AOI1 · Sentinel-2, 2023' },
        { kicker: 'Driver 3', title: 'Mining scars the landscape', text: 'Mining follows mineral deposits, so it produces scattered clearing rather than a continuous wave. In the second study area, the Carajás iron mine sits inside a protected forest surrounded by pasture.', caption: 'The Carajás mine, AOI2 · Sentinel-2, 2023' },
        { kicker: 'Driver 4', title: 'Fire finishes the job', text: 'Fire finalises clearing for pasture. It also escapes into standing forest and degrades it before it is classified as deforested. The models in this thesis never saw fire as an input. Keep that in mind for the results.', caption: '2023 burn scars at the pasture frontier, AOI2 · Sentinel-2 with MapBiomas Fire, 2023' },
      ],
      living: { eyebrow: 'The living map', title: 'Watch 24 years pass', text: 'Every year MapBiomas classifies the whole of Brazil from Landsat imagery. These are the two study areas, 150 × 150 km each, from 2000 to 2023. Press play, or drag the year. This yearly sequence is exactly what the models read.' },
      graph: { eyebrow: 'Causes and consequences', title: 'A web of drivers, not a single force', text: 'Pasture, roads, mining and fire push each other along. Hover a cause to trace its links, and select a node to read how it enters the model.' },
      field: { eyebrow: 'GIS and fieldwork', title: 'Satellites point, fieldwork confirms', text: 'Active frontiers are remote and can be dangerous to visit. Satellites see the whole region every year, so a model can show where field teams should go first.' },
    },

    idea: {
      kicker: 'Chapter two · The idea',
      title: 'Public resources into a tool',
      intro: 'A model can learn the shape of human activity across time, and use it to point toward the next frontier.',
      strip: ['Public data Brazil already produces, every year.', 'Turned into images of how close human activity is.', 'Read by a model that predicts next year’s clearing, cell by cell.'],
      stripNote: 'Easy to use with Google Earth Engine and Colab, and reproducible for any polygon by changing two lines.',
      goal: { eyebrow: 'The end goal', title: 'Understand how deforestation moves.', text: 'Connect satellite-visible human activity, such as pasture, roads, mining, fire and, in future, crops like coffee or soy, to the forest areas that may be endangered next, and understand the patterns behind them. Enforcement could be prioritised before clearing begins, regional drivers assessed, and the Indigenous territories at greatest risk identified.', caption: 'Roads, pasture and forest converging, AOI1.' },
      stands: {
        eyebrow: 'Where the model stands', title: 'It finds the direction. It cannot yet name the cell.',
        stat1: '0.82 – 0.96', stat1Label: 'overall accuracy across the four models', stat2: '13 – 64%', stat2Label: 'of newly cleared cells actually caught',
        works: { eyebrow: 'What works', title: 'It locates the frontier.', text: 'In pasture-driven AOI1 the CNN-LSTM’s false alarms are not random. They cluster where distance to pasture and to past clearing is small and shrinking fast. The model identifies the frontier direction and the zones of expansion.' },
        missing: { eyebrow: 'What is missing', title: 'It cannot pick the cell.', text: 'It cannot isolate which 3 × 3 km cells inside those zones will be cleared. It catches 32 to 64% of newly cleared cells in AOI1 and only 13 to 17% in fragmented AOI2. An accuracy of 0.95 can coexist with catching 13% of new clearing.' },
        diagram: { cleared: 'Already cleared', zone: 'Where the model points', next: 'Cleared the next year', caption: 'Stylised frontier. The model paints the zone ahead of the clearing, not the one cell that falls next.' },
      },
      timeline: { title: 'How the project evolved', items: ['Tables of distances per cell, exported from Earth Engine.', 'Autoencoder and XGBoost prototype, about 60% accuracy. Abandoned.', 'Rebuilt as multiband distance rasters read by a ResNet-18 CNN.', 'A second, fragmented study area and a CNN-LSTM that reads years in order.', 'Diagnostics: distance profiles, training-window tests and fire analysis.'] },
      quote: { text: 'Previous studies report accuracy. This one asks: of the cells cleared next year, how many did we flag?', cite: 'Compared with Mataveli et al. (2022), Silva et al. (2020) and Ball et al. (2022)' },
    },

    data: {
      kicker: 'Chapter three · The data',
      title: 'Two landscapes, one shared grid',
      intro: 'Public, Landsat-based maps become distance surfaces: every pixel knows how far it is from human activity.',
      overviewCaption: 'The two study areas inside the Legal Amazon. Forest in green, cleared land in brown.',
      areas: [
        { name: 'AOI1', tag: 'Contiguous pasture frontier along the Xingu', facts: ['About 7 km from the nearest Indigenous territory', 'Clearing advances as a continuous wave', 'About 70% of cells already deforested', '2,642 cells · 45 bands'] },
        { name: 'AOI2', tag: 'Fragmented clearing and active mining around Carajás', facts: ['About 3 km from the nearest Indigenous territory', 'Scattered clearing, no navigable rivers and more monitoring', 'About 60% of cells already deforested', '2,640 cells · 67 bands'] },
      ],
      recipe: {
        eyebrow: 'The recipe', title: 'How a map becomes a number',
        steps: [
          { kicker: 'Step 1', title: 'Start with a yearly classification', text: 'The workflow begins with the yearly MapBiomas land-cover classification: forest, pasture, agriculture, mining, water, urban. One map per year, 30 m pixels.', caption: 'MapBiomas classification of AOI2, 2022' },
          { kicker: 'Step 2', title: 'Keep only the activity', text: 'Each map is reduced to a binary mask for one variable: 1 where the activity exists, 0 elsewhere. Here, pasture in the year 2000.', caption: 'Pasture mask of AOI2, 2000' },
          { kicker: 'Step 3', title: 'Measure proximity', text: 'A Euclidean distance transform gives every pixel its distance to the nearest activity pixel. Blue means zero distance, red the farthest. A cell with pasture creeping toward it sees its blue area grow year after year.', caption: 'Distance to pasture, AOI2, 2000' },
          { kicker: 'Step 4', title: 'Stack years and variables', text: 'Repeat for each year and each variable, then stack the bands into one image: 22 years of deforestation distance, 22 of pasture, 22 of mining in AOI2, plus one static road band. That is 45 bands in AOI1 and 67 in AOI2.', caption: 'The four variables, stacked' },
          { kicker: 'Step 5', title: 'Lay a grid over the landscape', text: 'A 3 × 3 km grid covers each area. A cell is labelled 1 if at least one pixel inside it is classified as deforested that year. 2022 labels train the models; 2023 labels test whether they can see one year ahead.', caption: 'Observed cells, AOI1' },
        ],
      },
      compare: { eyebrow: 'Ground truth', title: 'What the classification sees', text: 'Drag to compare the satellite view of AOI2 with the MapBiomas classification the model was trained on. Pasture reads as pale yellow, forest as green, the Carajás mine as red.', before: 'Sentinel-2 · 2023', after: 'MapBiomas · 2022' },
      bands: { eyebrow: 'Four variables', title: 'The distance bands', text: 'Each variable produces one distance image per year. Mining exists only in AOI2. Roads are a single 2011 snapshot, repeated.' },
      datasets: { eyebrow: 'Sources', title: 'Datasets used', rows: [['Past deforestation', 'MapBiomas Collection 10 · 2000–2021 · yearly'], ['Pasture', 'MapBiomas Collection 9, pasture quality · 2000–2021 · yearly'], ['Mining', 'MapBiomas Collection 10.1, class 30 · 2000–2021 · AOI2 only'], ['Roads', 'GRIP4 (Meijer et al., 2018) · static 2011 snapshot'], ['Labels', 'MapBiomas Collection 10 · 2022 to train, 2023 to evaluate · binary per cell'], ['Fire scars', 'MapBiomas Fire Collection 4 · 2001–2022 · diagnostics only']] },
      roads: { title: 'New informal roads are invisible to the model.', text: 'The only available road layer is a 2011 snapshot. It cannot capture the changing access network that so often precedes clearing.', caption: 'GRIP4 roads over AOI1 land cover, 2022.' },
    },

    methods: {
      kicker: 'Chapter four · The methods',
      title: 'Two models, two ways to read time',
      intro: 'Same distance rasters, same cells, same split. One model reads the 22 years as a flat stack; the other follows them in order. They learned two different things.',
      patch: { eyebrow: 'The input', title: '35 × 35 pixels, 45 or 67 bands deep', text: 'Each grid cell is classified from a patch cropped around it and resized to 35 × 35 pixels. The raw distances are not normalised: a value of 0 means the activity is already here, 200 means it is far away, and that absolute meaning matters.' },
      models: [
        { eyebrow: 'Model A · CNN', question: 'How much has human activity approached this cell over 22 years?', flow: ['35 × 35 patch', '7 × 7 conv', '4 residual groups', 'average pool', '1 · sigmoid'], details: 'ResNet-18 trained from scratch; ImageNet weights are irrelevant to distance rasters. Binary cross-entropy, Adam at 1e-4, batch 8, 10 epochs. It reads the 22 years as one flat stack, so 2000 and 2021 are treated identically.', figure: '/figures/fig_arch_cnn.png' },
        { eyebrow: 'Model B · CNN-LSTM', question: 'How fast is human activity approaching right now?', flow: ['22 yearly snapshots', 'shared ResNet-18', '2-layer LSTM', 'temporal attention', '1 · sigmoid'], details: 'The same data reorganised into 22 yearly snapshots: 3 bands per step in AOI1, 4 in AOI2, with the road band repeated each year. A shared ResNet-18 extracts 512 features per year; a two-layer LSTM (hidden 128, dropout 0.3) reads them in order; attention weights the years; a 128 → 64 → 1 classifier decides. It can learn that distance to pasture has been shrinking steadily.', figure: '/figures/fig_arch_cnn_lstm.png' },
      ],
      split: { eyebrow: 'Honest testing', title: 'Keep neighbouring cells together', text: 'Cells are grouped into 20 km blocks; 80% of the blocks train and 20% test. A random split would inflate accuracy, because adjacent cells look almost identical and the model would simply memorise its neighbours.' },
      cutoff: { eyebrow: 'Picking the cutoff', title: 'Youden’s J on the test ROC curve', text: 'The threshold that best separates the classes on the 2022 test set is kept and applied to the 2023 prediction, as is standard practice (Ferri et al., 2019). Note how extreme the AOI1 CNN-LSTM cutoff is.', captions: ['AOI1 CNN · threshold 0.484', 'AOI1 CNN-LSTM · threshold 0.986', 'AOI2 CNN · threshold 0.390', 'AOI2 CNN-LSTM · threshold 0.730'] },
      signals: { eyebrow: 'What each model learned', title: 'Cumulative distance versus recent acceleration', text: 'The diagnostics trace the average distance to past clearing, year by year, for the new cells each model caught and the ones it missed. The two models caught almost opposite groups: what the CNN found far away and converging, the CNN-LSTM missed, and the close, accelerating cells the CNN-LSTM found were the CNN’s misses.', cnn: { title: 'The CNN learned how far things had come', text: 'It sees the 22 years as one stack of bands, so 2000 and 2021 count the same. The new cells it caught started far from clearing, 106 pixels on average in 2000, and had closed that gap to 20 by 2021: a long, steady convergence with no acceleration at the end.', stat: '−86', statLabel: 'pixels of convergence over 22 years in the cells the CNN caught' }, lstm: { title: 'The CNN-LSTM learned how fast they were coming', text: 'It reads the years in order, carries a memory forward and weights the years that matter most. The new cells it caught were already close and approaching faster at the end: convergence sped up from 0.82 to 1.04 pixels a year over the last five years, the only accelerating group in AOI1.', stat: '0.82 → 1.04', statLabel: 'pixels a year, first five years versus last five, in the cells the CNN-LSTM caught' } },
      why: { eyebrow: 'Why the CNN-LSTM did better', title: 'A frontier is a rate, not a distance', items: ['New clearing in AOI1 happens where pasture and past clearing are already close and getting closer quickly. A sequence model can represent “the distance dropped sharply in recent years after being stable”. A flat stack cannot, so the CNN-LSTM caught 16 of the 25 new cells against 8 for the CNN.', 'Its 305 false alarms are not noise. They line the edge of the cleared area along the river corridor and the top-right cluster, exactly where the CNN had also failed on persistent clearing. The model found the direction and the zones of expansion, even where it could not name the cell.', 'The price was accuracy, 0.95 down to 0.82, and the slow-convergence cells the CNN found, which the CNN-LSTM ignored. The two signals are mutually exclusive in AOI1 and both too faint in AOI2. That is why the next architecture should see raw distances and year-over-year change together.'], more: 'Patch size, the two architectures, the spatial block split and the threshold choice are documented on the system page.', link: 'How the models are built and tested' },
    },

    results: {
      kicker: 'Chapter five · The results',
      title: 'What the models learned',
      intro: 'Both models learn meaningful patterns. The decisive question is whether they catch the cells that are newly cleared at the frontier.',
      steps: [
        { kicker: 'First look', title: 'Accuracy is high everywhere', text: 'On the 2022 test set, accuracy ranges from 0.83 to 0.96 and precision, recall and F1 follow. By the usual yardstick, all four models work.', visual: { kind: 'chart', chart: 'testMetrics' } },
        { kicker: 'Second look', title: '…but most new clearing is missed', text: 'Ask a harder question: of the cells that were forest in 2022 and cleared in 2023, how many did the model flag? In AOI1, 32% for the CNN and 64% for the CNN-LSTM. In AOI2, 13% and 17%. Overall accuracy hides this frontier gap.', visual: { kind: 'chart', chart: 'frontier' } },
        { kicker: 'Reading the map', title: 'Six outcomes per cell', text: 'This is the CNN-LSTM’s map of AOI1. Every 3 × 3 km cell falls into one of six outcomes once the 2023 truth is known. Hover the legend to isolate a class. Most of the map is yellow and black: clearing that was already there, and forest the model correctly left alone.', visual: { kind: 'map', aoi: 1, model: 'lstm' } },
        { kicker: 'What everyone gets right', title: 'The established landscape', text: 'Persistent clearing is easy. The CNN-LSTM labels 1,741 cells correctly as already cleared and leaves 435 forest cells alone. The plain CNN does this part even better, with 1,810 and 693. Neither number locates the next frontier.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'persistent_predicted' } },
        { kicker: 'The frontier', title: 'Where it over-reaches', text: 'Brown is a false alarm: forest the model expected to fall. The CNN-LSTM raises 305 of them, against 47 for the CNN. But look where they sit. They are not scattered; they line the edge of the cleared area along the river corridor and the top-right cluster.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'false_positive' } },
        { kicker: 'The frontier', title: 'What it catches', text: 'Green is new clearing flagged a year in advance: 16 of the 25 cells cleared in 2023, where the CNN caught 8. Doubling frontier detection cost accuracy, which fell from 0.95 to 0.82, because of those false alarms.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'new_caught' } },
        { kicker: 'The frontier', title: 'What it still misses', text: 'Red is new clearing nobody flagged: 9 cells. They sit right next to the brown ones. The model senses the boundary is about to move, but cannot say which adjacent cell goes next.', visual: { kind: 'map', aoi: 1, model: 'lstm', highlight: 'new_missed' } },
        { kicker: 'Second area', title: 'A different kind of frontier', text: 'Now AOI2. Same model, same training, and the map goes quiet: 55 false alarms and only 4 of 23 new cells caught. This is not a worse model, it is a different landscape with different patterns of deforestation. AOI2 has no navigable rivers, lies 3 km from an Indigenous territory with monitoring, and its clearing is scattered around mines and small lots. Mining expands where the minerals are, not where the last pasture ended, so there is no contiguous wave for the model to follow. Pasture also expands more cautiously, so clearing is less visibly predictable. In AOI1, pasture grows naturally into neighbouring cells; here, in AOI2, lies the true challenge for prediction.', visual: { kind: 'map', aoi: 2, model: 'lstm', highlight: 'new_caught' } },
        { kicker: 'Second area', title: 'A signal too faint to separate', text: 'The diagnostics explain the silence. In AOI2 every group of cells converges toward clearing far more slowly than in AOI1: the yearly change in distance is a fraction of the AOI1 rates, and it is irregular rather than steady. The red cells do approach pasture and past clearing faster than the untouched forest around them, but the gap is too small for either architecture to separate reliably. The few brown cells still hug the deforested boundary, and the red ones sit nearby: the model senses an advance it cannot yet resolve.', visual: { kind: 'map', aoi: 2, model: 'lstm', highlight: 'new_missed' } },
        { kicker: 'The missing input', title: 'The signal the models never saw', text: 'Missed frontier cells burned about five times more often than true negatives in the three years before. Fire was never an input. The information needed to improve frontier prediction is already in the public data.', visual: { kind: 'chart', chart: 'fire' } },
      ],
      slider: { eyebrow: 'Observed vs predicted', title: 'Did the model see it coming?', text: 'The left half is what actually happened in 2023; the right half is what the model predicted a year earlier. Terracotta marks new clearing on both sides. Drag the handle, switch areas and models, and hover any cell for its probability.' },
      variables: { title: 'What each variable did', items: ['Pasture · AOI1: the strongest signal, converging up to 16 pixels a year toward persistent cells.', 'Mining · AOI2: matters for established clearing, not for new frontier cells.', 'Roads: a single 2011 snapshot, so no temporal signal at all.'] },
      next: { title: 'What comes next', items: ['Add fire scars as a predictor: the most direct and feasible step.', 'Add dynamic informal roads: the most promising, and technically the hardest.', 'An architecture that sees both raw distances and year-over-year change, so convergence and acceleration are weighed together.'], more: 'Also: diagnose the profiles of false alarms and misses, and scale to more areas, especially around Indigenous lands.' },
      live: { eyebrow: 'Phase 2 · interactive prediction', title: 'Run the model live', text: 'In a second phase the models will run on a server and paint predictions cell by cell for any trained window. The controls are shown disabled until then.', area: 'Area', window: 'Window', model: 'Model', run: 'Run model' },
    },
    closing: { text: 'Fieldwork is costly.', strong: 'Prediction can help focus attention.', link: 'Follow the system' },
  },

  system: {
    intro: { eyebrow: 'The pipeline · from pixel to prediction', title: 'Four stages.', titleEm: 'One moving frontier.', lede: 'Open satellite collections become spatial evidence, then a map of what may come next. Select a stage to see how it works.' },
    journey: { eyebrow: 'The research pipeline', title: 'From raw signal to useful warning', text: 'Four steps turn open satellite observations into a one-year-ahead, cell-level prediction. Everything runs on Google Earth Engine and Colab.', labels: ['Collect', 'Process', 'Train', 'Visualise'], open: 'Open details', step: 'Step', receives: 'Receives', inside: 'Inside', handsOver: 'Hands over', from: 'from', to: 'to', backTo: 'Back to' },
    nodes: [
      { title: 'Data collection', subtitle: 'Google Earth Engine · Python API', role: 'Gathers what humans have done to the forest, year by year.', receives: 'An area and a range of years', does: ['Pulls yearly MapBiomas maps of deforestation, pasture and mining', 'Adds the road network (GRIP4)', 'Cuts everything to the 150 × 150 km area'], hands: 'One map per activity per year, 2000–2021', note: 'Change the polygon and the years, and the same code runs anywhere in Brazil.' },
      { title: 'Data processing', subtitle: 'Grid · binarise · distance · stack', role: 'Turns maps of where things are into how close they are.', receives: 'One map per activity per year', does: ['Splits the area into 2,642 cells of 3 × 3 km', 'Measures, for every pixel, the distance to the nearest clearing, pasture, mine and road', 'Stacks all years into one image, and marks each cell as cleared or not'], hands: 'One 45-layer image and a label per cell', note: 'AOI2 has 67 layers, because it adds 22 years of mining.' },
      { title: 'Model training', subtitle: 'PyTorch · Colab', role: 'Learns what the approach of clearing looks like before it arrives.', receives: 'The 45-layer image and the labels', does: ['Cuts each cell out as a small 35 × 35 patch', 'Keeps whole 20 km blocks apart for testing, so the model is tested on places it never saw', 'Trains two readers: the CNN sees all years at once, the CNN-LSTM reads them in order'], hands: 'A probability of clearing for every cell', note: 'A cut-off turns each probability into a yes or no.' },
      { title: 'Visualisation and diagnostics', subtitle: 'Maps · profiles · fire · windows', role: 'Checks the predictions against what really happened, and asks why.', receives: 'Predictions and the real 2023 clearing', does: ['Sorts every cell into one of six outcomes and maps them', 'Compares how clearing approached caught and missed cells', 'Checks the fire history of the cells the models missed'], hands: 'Maps, and what the model should learn next', note: 'The fire check found the signal the models were missing. That loops back to Collect as the next variable to add.' },
    ],
    training: { eyebrow: 'Training details', title: 'How the models are built and tested', intro: 'The input patch, the two architectures, the spatial split and the cutoff: everything the results depend on but the story does not need.' },
    flow: { eyebrow: 'As drawn in the thesis', title: 'The pipeline in one view', text: 'Data collection, spatial processing, model training and diagnostics assembled as a reusable workflow.', caption: 'Flowchart from the thesis.' },
    reproduce: { eyebrow: 'Open research', title: 'Three steps from data to diagnosis', repo: 'Open the repository', steps: [{ tag: 'Collect', title: 'Collect', text: 'Run the Earth Engine pipeline for your polygon and years.', link: 'Pipeline class' }, { tag: 'Train', title: 'Train', text: 'Train either model on the exported GeoTIFF with the pipeline class.', link: 'Model code' }, { tag: 'Visualise', title: 'Visualise', text: 'Explore prediction maps, variable diagnostics and fire analysis.', link: 'Diagnostic tools' }], note: 'The pipeline is reusable for any area by changing the polygon and the years.' },
  },
}
