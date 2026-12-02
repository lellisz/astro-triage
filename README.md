[Português](README.md) · [English](README.en.md)

# astro-triage

Classificação de fontes do **Gaia DR3** em **estrela, galáxia ou quasar**, com rótulos
espectroscópicos do **SDSS**, e um dashboard estático que mostra os resultados.

> **Status: dashboard local para portfólio; hospedagem futura.** O site roda na sua máquina a
> partir de um export estático. Não há versão publicada.

> **Todo número deste projeto é PROVISÓRIO.** Os motivos:
> 1. várias células ficam abaixo do piso de relato (poucos objetos para uma taxa confiável) e
>    aparecem como n/a;
> 2. a [ADR 0006](docs/adr/0006-deep-learning-tabular-comparison.md), o protocolo da comparação
>    com deep learning, ainda está em proposta: o congelamento da validação existe e o teste foi
>    aberto uma vez para decidir e, depois de uma perda de dados, uma vez para reproduzir o mesmo
>    cálculo ([ADR 0007](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md)), mas a
>    aceitação está aberta.
>
> Por isso este README não traz métricas. Os valores estão no dashboard, sempre com o selo
> PROVISÓRIO.

## Vídeo (30 s)

| Português | English |
|---|---|
| [![Assistir ao vídeo em português: abertura com estrela, galáxia e quasar](docs/video/capa-pt.jpg)](docs/video/astro-triage-pt.mp4) | [![Watch the video in English: opening with star, galaxy and quasar](docs/video/capa-en.jpg)](docs/video/astro-triage-en.mp4) |
| [▶ Assistir](docs/video/astro-triage-pt.mp4) | [▶ Watch](docs/video/astro-triage-en.mp4) (screens in Portuguese) |

![Visão geral do dashboard no modo simples: a pergunta central, a resposta, os cartões de acerto e de pureza de quasar e o mapa do céu em miniatura](docs/img/01-visao-geral.png)

## A pergunta

Um classificador com acerto geral alto pode ser ruim justamente na classe rara. Entre as fontes do
Gaia, quasares são poucos; um modelo pode acertar quase tudo e, ainda assim, quase nada do que ele
chama de quasar ser quasar de fato. O projeto responde a duas perguntas:

1. **Quão confiável é a classificação estrela/galáxia/quasar**, olhando pureza e completude por
   classe, região do céu e prior de quasar, e não só o acerto geral?
2. **Redes neurais superam o LightGBM** nessa tarefa tabular, com o mesmo sinal de entrada e um
   protocolo pré-registrado?

## Dados

- **Gaia DR3**: fotometria e astrometria das fontes (a entrada do modelo).
- **SDSS**: classes espectroscópicas usadas como rótulo, obtidas por cruzamento de posição com o
  Gaia ([ADR 0002](docs/adr/0002-labels-and-circularity.md),
  [ADR 0004](docs/adr/0004-no-login-data-path.md)).
- A população não tem corte de magnitude (emenda da
  [ADR 0001](docs/adr/0001-storage.md)).
- A divisão treino/validação/teste é por região do céu
  ([ADR 0003](docs/adr/0003-split-and-priors.md)), para que vizinhos no céu não vazem entre os
  conjuntos.

**Nenhum dado bruto está no repositório.** Ele guarda só código, testes e documentação; os termos
de uso dos dados estão em [`manifests/README.md`](manifests/README.md). Os rótulos do SDSS
carregam o viés de seleção do cruzamento, e parte do Gaia DSC foi treinada com objetos do SDSS,
o que torna a comparação com ele parcialmente circular (ADR 0002).

## Método

- **Modelo principal**: LightGBM com calibração de probabilidade, avaliado em duas regras de
  decisão ("como entregue" e "ajustada ao prior") e em três priors de quasar.
- **Baseline**: o classificador do próprio Gaia, o **Gaia DSC**.
- **Comparação com deep learning**: um **MLP** e um **FT-Transformer** treinados com o mesmo sinal
  tabular, várias sementes, comparados ao LightGBM com intervalos de confiança por bootstrap e
  regra de veredito pré-registrada ([ADR 0006](docs/adr/0006-deep-learning-tabular-comparison.md),
  [ADR 0007](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md)). Quando o
  intervalo não exclui zero, o veredito é "sem diferença detectável": falta de poder estatístico,
  não igualdade.
- **Camada 2** (modelo de linguagem via API da NVIDIA): encerrada só com o piloto de validação, sem
  avaliação em teste ([ADR 0005](docs/adr/0005-layer2-nemotron-nvidia-api.md)).

![Comparação com DL no modo técnico: cartões do LightGBM, do MLP e do FT-Transformer e a tabela de veredito por classe com intervalos de confiança](docs/img/03-comparacao-dl-tecnico.png)

## O dashboard

Site estático em Next.js (`web/`), alimentado por JSON e figuras SVG (matplotlib) que o exportador
Python `astro_triage.web_export` gera a partir dos dados locais. O site só mostra agregados, nunca
dado por objeto ([ADR 0008](docs/adr/0008-web-frontend-nextjs-static-json.md)).

Páginas: **Visão geral**, **Mapa do céu**, **Galáxias**, **Comparação com DL**, **Gráficos**,
**Método** e **Glossário**. Cada página tem dois modos:

- **modo simples** (padrão): linguagem direta, sem jargão;
- **modo técnico**: intervalos de confiança, tabelas e notas de método. Ligue pela caixa
  "Modo técnico" no topo ou acrescente `?tecnico=1` ao endereço.

![Mapa do céu no modo simples: mapa Mollweide das regiões do teste, com a taxa de erro em escala de cinza e anéis vazios nas regiões abaixo do piso](docs/img/02-mapa-do-ceu.png)

## Como rodar o dashboard localmente

Os comandos abaixo foram executados no Windows, em PowerShell, a partir da raiz do repositório.

Requisitos: Python 3.12 (as versões de `requirements.txt` foram fixadas no CPython 3.12.5) e
Node.js 20.9 ou mais novo (`engines` em `web/package.json`). Para exportar os números você precisa
da pasta de dados local com a release `full_v0` (`<raiz dos dados>\interim\full_v0\`), que não
vem com o repositório.

**1. Ambiente Python**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Exportar os dados do site**

A raiz dos dados é a pasta `data\` na raiz do repositório. Se os seus dados estão em outro lugar,
aponte `ASTRO_DATA_ROOT` para ela (a exportação só lê essa pasta). O pacote fica em `src\`, então
defina `PYTHONPATH`:

```powershell
$env:ASTRO_DATA_ROOT = "D:\caminho\para\data"   # só se os dados não estiverem em .\data
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m astro_triage.web_export --release full_v0 --out web\data
```

A saída fica em `web\data\full_v0\` (JSON e `figures\`). Essa pasta é ignorada pelo git.

**3. Instalar e gerar o site estático**

```powershell
cd web
npm ci
$env:ASTRO_RELEASE = "full_v0"; $env:ASTRO_WEB_DATA = "$PWD\data"
npm run build
```

`ASTRO_RELEASE` nomeia a release exportada e `ASTRO_WEB_DATA` aponta para a pasta que a contém.
O site sai em `web\out\`.

**4. Servir e abrir**

```powershell
cd ..
.venv\Scripts\python.exe -m http.server 3100 --bind 127.0.0.1 --directory web\out
```

Abra `http://127.0.0.1:3100/` (modo simples) ou `http://127.0.0.1:3100/?tecnico=1` (modo
técnico). Para parar o servidor, `Ctrl+C`.

## Testes e lint

Python, na raiz (os testes não precisam da pasta de dados; os que dependem dela são pulados):

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

Alguns testes da comparação com deep learning dependem do `torch`, que não está em
`requirements.txt`: sem ele, eles falham. O CI instala `requirements-dl.txt` (que inclui o
`torch` de CPU); veja `.github/workflows/ci.yml`.

Site, em `web\`. Os testes leem o build feito com a fixture sintética, então gere esse build antes:

```powershell
cd web
npm run lint
npm run typecheck
$env:ASTRO_RELEASE = "fixture_v0"; $env:ASTRO_WEB_DATA = "test/fixtures"
npm run build
npm test
```

Esse build sobrescreve `web\out` com os dados sintéticos. Para voltar a ver o dashboard com
os dados reais, refaça o build do passo 3 antes de servir.

Não rode o pytest e o build do site ao mesmo tempo.

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| `src/astro_triage/` | pacote Python: ingestão, rótulos, dataset, divisão do céu, modelos, avaliação, dashboard e `web_export` |
| `scripts/` | linhas de comando do pipeline (montar dataset, treinar, avaliar, cruzar catálogos) |
| `queries/` | consultas ADQL usadas na obtenção dos dados |
| `manifests/` | manifestos e termos de uso dos dados |
| `tests/` | testes do Python (pytest) |
| `web/` | site estático em Next.js; testes em `web/test/` (vitest) |
| `docs/adr/` | decisões de arquitetura (ADR 0001 a 0008) |
| `docs/specs/`, `docs/results/`, `docs/research/` | especificações, manifesto de resultados e pesquisas de apoio |
| `kaggle/` | código dos treinos de deep learning rodados no Kaggle (sem dados) |

As decisões de projeto estão em [`docs/adr/`](docs/adr/):
[0001 armazenamento](docs/adr/0001-storage.md) ·
[0002 rótulos e circularidade](docs/adr/0002-labels-and-circularity.md) ·
[0003 divisão do céu e priors](docs/adr/0003-split-and-priors.md) ·
[0004 caminho dos dados sem login](docs/adr/0004-no-login-data-path.md) ·
[0005 camada 2](docs/adr/0005-layer2-nemotron-nvidia-api.md) ·
[0006 comparação com deep learning](docs/adr/0006-deep-learning-tabular-comparison.md) ·
[0007 reexecução determinística](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md) ·
[0008 front end estático](docs/adr/0008-web-frontend-nextjs-static-json.md).

## Licença

Código sob a licença MIT ([LICENSE](LICENSE)). Os dados do Gaia seguem a licença CC BY-NC 3.0 IGO
e não são redistribuídos aqui; termos e citações (parte ainda pendente de verificação) estão em
[`manifests/README.md`](manifests/README.md).
