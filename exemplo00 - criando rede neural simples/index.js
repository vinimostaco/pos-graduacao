import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
  const model = tf.sequential();
  //primeira camada da rede
  // entrada de 7 posições --> idade normalizada, 3 cores, 3 localizações

  //80 neuronios = aqui eu coloquei tudo isso porque tem pouca base de treino. Quanto mais neuronio, mais complexidade a rede pode aprender e consequentemente mais processamento ela vai usar

  // A relu age como um filtro:É como se ela deixasse somente os dados interessantes seguirem viagem na rede. Se a informação chegou nesse neuronio é positiva, passa pra frente. Se for 0 ou negativa pode jogar fora.
  model.add(tf.layers.dense({inputShape: [7], units: 80, activation: 'relu'}))

  //saida vai ter 3 neuronios porque tem 3 categorias (premium, medium, basic)
  // activation softmax normaliza a saidaem probabilidades, ou seja, a soma dos 3 neuronios vai ser igual a 1. Assim a rede pode dizer: "eu acho que a pessoa é premium com 70% de certeza, medium com 20% e basic com 10%". Se fosse sem softmax, a rede poderia dizer: "eu acho que a pessoa é premium com 0.8, medium com 0.5 e basic com 0.3", o que não faz sentido porque a soma daria mais que 1.
  model.add(tf.layers.dense({units: 3, activation: 'softmax'}))


  //compilando o modelo: Adam(adaptative amount estimation) é um treinador pessoal moderno para redes neurais que ajusta os pesos de forma eficiente e inteligente, portanto, vai aprender com historico de erros e acertos.
  model.compile({
    optimizer: 'adam',
    loss: 'categoricalCrossentropy', // loss:compara o que um modelo acha (scores de cada categoria com a resposta certa).
    metrics: ['accuracy'] // quanto mais distante da previsao do modelo da resposta correta maior o valor da loss, e quanto mais proximo, menor a loss. O objetivo do treinamento é minimizar a loss.
  })

  //exemplo classico desse compialdor:classificacao de imagens,recomendação (o que estamos fazendo agr), categorização de usuario
  //qualquer coisa em que a resposta certa é apenas uma entre varias possiveis.

  //---
  //treinamento do modelo
  await model.fit(inputXs, outputYs, {
    verbose: 0, //pra n mostrar os logs. tamo usando o callback pra mostrar a cada 10 epochs
    epochs: 100, //quantas vezes o modelo vai passar por todo o dataset de treino. Quanto mais epochs, mais o modelo vai aprender, mas cuidado com overfitting (quando o modelo aprende tão bem os dados de treino que não generaliza bem para novos dados).
    shuffle: true, //embaralha os dados a cada epoch, para evitar que o modelo aprenda uma ordem específica dos dados, o que pode levar a um aprendizado ruim.
    // callbacks: {
    //   onEpochEnd: (epoch, logs) => {
    //     console.log(`Epoch ${epoch}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
    //   }
    // }
  })

  return model
}

async function predict(model, inputTensor) {
  //transformar o array js em tensor
  const tfInputa = tf.tensor2d(inputTensor)

  //fazer a previsão usando o modelo treinado
  const prediction = model.predict(tfInputa)

  //converter a previsão de tensor para array js
  const predictionArray = await prediction.array()

  return predictionArray[0].map((probabilidade, index) => ({probabilidade, index}))
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

//quanto mais dado melhor, assim o algoritmo consegue entender melhor os padroes complexos dos dados
const model = await trainModel(inputXs, outputYs)

//criar uma pessoa que nao participou do treino

const pessoa = {
    nome: "zé",
    cor: 'verde',
    idade: 28,
    localizacao: 'Curitiba'
}

//normalizando a idade da nova pessoa usando o mesmo padrao do treino

//exemplo idade min = 25 e idade max = 40, entao a idade normalizada do zé seria (28-25)/(40-25) = 0.2

const pessoaTensorNormalizado = [
  [
    0.2, // idade normalizada
    0,   // azul
    0,   // vermelho
    1,   // verde
    0,   // São Paulo
    0,   // Rio
    1    // Curitiba
  ]
]

const predicoes = await predict(model, pessoaTensorNormalizado)

const results = predicoes.sort((a, b) => b.probabilidade - a.probabilidade).map(p => `${labelsNomes[p.index]}: ${(p.probabilidade * 100).toFixed(2)}%`).join('\n')

console.log(results)