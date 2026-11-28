# PLN 2026/2027 — Meta 3: resposta a perguntas+Rag e comparação dos resultados

O projeto compara o AMALIA e o Llama 3.1 8B em perguntas de resposta curta, com avaliação lexical e semântica. Os conjuntos originais de treino e teste estão em `data/`; por omissão são avaliados em conjunto, sem treino dos modelos.

## Preparação

No ambiente virtual Python, instalar as dependências e os modelos no Ollama.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull teex/amalia:q4_K_M
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

Linux/macOS (bash), criando o ambiente virtual se ainda não existir:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull teex/amalia:q4_K_M
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

Nos restantes comandos, `.\.venv\Scripts\python.exe` (Windows) equivale a `.venv/bin/python` (Linux/macOS). As versões das dependências diretas estão fixadas em `requirements.txt`; `scikit-learn` é necessário para o modo `--rag`.

O serviço Ollama tem de estar disponível em `http://localhost:11434`. O BERTScore usa o codificador [Albertina 100M PTPT](https://huggingface.co/PORTULAN/albertina-100m-portuguese-ptpt-encoder), adaptado com dados de português europeu, com a 12.ª camada. O modelo deriva do DeBERTa desenvolvido para inglês e reutiliza o seu tokenizador; não foi treinado exclusivamente de raiz em português. A escolha da camada não foi calibrada com avaliações humanas. O primeiro uso pode necessitar de acesso à rede para descarregar o modelo. Os pesos são convertidos para `float32` antes da avaliação; CUDA é utilizada quando disponível, caso contrário usa-se a CPU. Os modelos não devem ser incluídos na entrega.

## Execução e retoma

Windows (PowerShell):

```powershell
# Ensaio independente com uma pergunta por modelo
.\.venv\Scripts\python.exe main.py all --limit 1 --run-id verificacao-ptpt

# Experiência completa: 453 perguntas, dois modelos e respetivos julgamentos
.\.venv\Scripts\python.exe main.py all --run-id nova-ptpt
```

Linux/macOS (bash), com o ambiente virtual ativo:

```bash
# Ensaio independente com uma pergunta por modelo
python main.py all --limit 1 --run-id verificacao-ptpt

# Experiência completa: 453 perguntas, dois modelos e respetivos julgamentos
python main.py all --run-id nova-ptpt
```

As fases `generate`, `judge`, `score` e `analyze` podem ser executadas separadamente, com os mesmos argumentos e `--run-id`. Após interrupção, repetir o comando retoma as previsões e os vereditos já guardados. O manifesto impede a retoma se os dados, os modelos, os prompts, o código ou a configuração tiverem mudado; nesse caso, usar outro `--run-id`.

Para recalcular apenas as métricas de uma experiência compatível e completa, preservando as suas previsões e vereditos, criar uma análise separada. O exemplo pressupõe que as caches JSONL da execução `principal` estão disponíveis localmente; não são versionadas:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe main.py score --run-id nova-estatistica --source-run principal
.\.venv\Scripts\python.exe main.py analyze --run-id nova-estatistica --source-run principal
```

Linux/macOS (bash):

```bash
python main.py score --run-id nova-estatistica --source-run principal
python main.py analyze --run-id nova-estatistica --source-run principal
```

`--source-run` verifica os dados, modelos, prompts e módulos usados para geração e julgamento, regista o hash do manifesto de origem e nunca altera a experiência original. Usar sempre esta opção nas fases `score` e `analyze` da análise derivada; se a origem não estiver completa, a pontuação falha, salvo com `--allow-partial`.

Para recalcular apenas as tabelas estatísticas de uma análise já exportada, sem repetir a geração, sem reescrever as restantes tabelas e sem revalidar o manifesto:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe main.py analyze --run-id principal-ptpt --source-run principal --stats
```

Linux/macOS (bash):

```bash
python main.py analyze --run-id principal-ptpt --source-run principal --stats
```

O modo `--stats` lê o `all_results.csv` existente e regrava `tabela_estatistica.csv` e `tabela_por_tema_ic.csv`; não cria nem altera o manifesto, pelo que também pode ser usado em execuções anteriores à introdução de `stats.py`. `--source-run` é ignorado nesse modo: a proveniência das previsões está no manifesto da execução, que não é modificado.

Opções relevantes: `--split both|train|test`, `--limit`, `--train`, `--test`, `--models`, `--judge-model`, `--bert-model`, `--bert-num-layers`, `--bert-batch-size`, `--output-dir` e `--run-id`. `--allow-partial` permite avaliar uma execução incompleta, identificando-a como parcial; sem essa opção, previsões ou julgamentos em falta impedem a pontuação. `--stats` limita `analyze` às tabelas estatísticas. A comparação exigida na Meta 2 deve usar AMALIA e pelo menos outro LLM aberto com menos de 21 mil milhões de parâmetros.

### Validação humana do juiz

A fase `validate-judge` extrai uma amostra estratificada e reprodutível de 100 pares (pergunta, referência, resposta), com 50 vereditos CORRETO e 50 INCORRETO do juiz, usando seed 42. Só lê as caches de previsões e julgamentos: não escreve nelas, não cria manifesto e não altera análises. Se algum estrato tiver menos de 50 casos, usa o máximo disponível e avisa.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe main.py validate-judge --run-id principal
```

Linux/macOS (bash):

```bash
python main.py validate-judge --run-id principal
```

O ficheiro `results/meta2/<run-id>/validacao_juiz.csv` tem as colunas `id`, `Modelo`, `Tema`, `Metodo`, `Pergunta`, `Gold`, `Pred`, `juiz` e `humano`; a última fica vazia para preencher com `1` (juiz correto) ou `0` (juiz incorreto). Depois de preenchida:

```powershell
.\.venv\Scripts\python.exe main.py judge-agreement --run-id principal
```

A fase `judge-agreement` exige `0` ou `1` em todas as linhas e grava `validacao_juiz_resumo.csv` com o número de casos, o acordo bruto, o kappa de Cohen, a precisão e o recall do juiz e a matriz de confusão (`tp`, `fp`, `fn`, `tn`), considerando CORRETO a classe positiva. Nenhuma destas fases entra em `all`.

### Auditoria das referências

`scripts/auditar_referencias.py` gera uma lista de casos a rever à mão, sem corrigir nem reescrever os TSV:

```powershell
.\.venv\Scripts\python.exe scripts\auditar_referencias.py
```

O resultado fica em `auditoria_referencias.csv` (`id`, `Tema`, `Pergunta`, `Resposta`, `motivo`, `gravidade`), ordenado por gravidade. Deteta perguntas duplicadas ou quase duplicadas (similaridade de Jaccard dos tokens ≥ 0,90), respostas de um único token muito curto, respostas sem tokens ou com caracteres inválidos, perguntas com anos de 2022 em diante ou expressões dependentes da data (`atual`, `atualmente`, `mais recente`), casos em que o juiz dá CORRETO com ROUGE-L abaixo de 0,1 e perguntas em que todos os modelos dão a mesma resposta sem conter a referência. A parte que depende dos resultados usa o `all_results.csv` mais recente das análises; `--results` permite escolher outro ficheiro, `--split` restringe a divisão e `--train`/`--test`/`--output` os restantes caminhos. O script só lê o dataset; as correções são sempre manuais.

Os dados de cada execução ficam em `results/meta2/<run-id>/`: o manifesto regista hashes dos ficheiros e modelos, versões das dependências, prompts e parâmetros; as caches JSONL registam a identidade das perguntas e respostas. As tabelas e gráficos ficam em `analises/<escopo>_completa/` ou `analises/<escopo>_parcial/`. Os resultados históricos diretamente em `results/` são preservados e não são reutilizados pela nova execução.

## Avaliação

- **EM**, **Contains** e **ROUGE-L F1** usam tokens normalizados sem distinção de maiúsculas, acentos e pontuação.
- **BERTScore F1** usa embeddings contextuais; **Judge** é um veredito automático do Qwen 2.5 7B em relação à resposta de referência.
- As tabelas agrupam por modelo, tema, método de origem da pergunta (`HUM`/`LLM`) e autor. As médias comparam apenas perguntas comuns a todos os modelos e, para cada métrica, apenas casos com valores disponíveis para todos; as colunas `n_*` indicam o número de valores usados.
- Respostas inválidas do juiz são identificadas e excluídas das médias, não consideradas incorretas. O juiz não substitui uma avaliação humana. As referências podem ser discutíveis ou sensíveis à data.
- `erros_juiz.csv` e `juiz_certo_metrica_lexical_baixa.csv` apoiam a análise de erros e discrepâncias.
- `tabela_estatistica.csv` contém médias e diferenças AMALIA − outro modelo para cada métrica, com IC percentil bootstrap a 95% (10 000 reamostragens, seed 42), emparelhado por pergunta nas diferenças. Apresenta testes bicaudais de McNemar exato (binomial) para Judge e Contains e Wilcoxon emparelhado para ROUGE-L e BERTScore. Os valores-p não são corrigidos para comparações múltiplas; não estabelecem correção factual.
- `tabela_por_tema_ic.csv` apresenta, por tema, modelo e métrica, a média, o IC, o número de perguntas comuns (`n_tema`) e o número com valores válidos para todos os modelos (`n`). Sinaliza `n<30` por métrica; com menos de duas observações, o IC fica vazio. Os IC de temas pequenos exigem especial cautela.

A inclusão de `stats.py` e das versões de NumPy e SciPy no manifesto altera a proveniência face às execuções anteriores. Para uma nova análise pelo CLI, escolher outro `--run-id` e usar `--source-run` com uma origem compatível; executar `score` e depois `analyze` para esse novo identificador.

## Estrutura e limites

`main.py` chama `qa_pipeline/cli.py`. A configuração central está em `qa_pipeline/config.py`. Os restantes módulos tratam dados, cliente Ollama, cache, geração, julgamento, métricas, recuperação lexical, análise e validação humana do juiz. Os testes são executados com `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (Windows) ou `python -m unittest discover -s tests -v` (Linux/macOS, com o ambiente ativo).

O enunciado do projeto (`Projeto_Enunciado_26_27.pdf`) é fornecido pela unidade curricular e não é versionado; a cópia local está na pasta acima do repositório. Do diretório `results/` são versionados o `manifest.json` de cada experiência, o `all_results.csv` e as `tabela_*.csv` das análises; as caches `*.jsonl`, as figuras, os modelos e os ficheiros `validacao_juiz*.csv` (anotações humanas locais) ficam fora do repositório.

### Experiências RAG com fontes externas

`--rag` exige agora `--rag-index`: não recupera respostas do dataset. Os resultados antigos de `results/rag-experimental/` não são reutilizados. O novo percurso usa documentos externos, ChromaDB persistente e embeddings `bge-m3:latest` no Ollama. As respostas de referência são usadas exclusivamente pelo julgamento e pelas métricas.

O catálogo `configs/rag_sources.json` contém 46 URLs iniciais para os 23 temas, de fontes institucionais/especializadas e da Wikipédia. Combina textos em português e inglês. Os URLs institucionais foram identificados em pesquisa; HTTP, permissões de recolha e extração são verificados por `prepare`. É uma coleção inicial, não uma garantia de resposta a todas as perguntas. Para adicionar PDF com texto, TXT, Markdown ou HTML local, copiar o objeto `local_source_example` para a lista `sources` e preencher o caminho e os metadados. Caminhos relativos partem da pasta do catálogo. Nunca adicionar datasets, resultados ou relatórios QA. A licença de um projeto de código não concede direitos sobre todos os conteúdos dos sites.

Instalar as dependências atualizadas e garantir o modelo de embeddings:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull bge-m3:latest
```

A sequência abaixo é explícita: `plan` e `run` sem `--execute` não usam rede, não chamam modelos e não escrevem resultados. `prepare` descarrega documentos e calcula embeddings; as restantes fases só usam a coleção congelada.

```powershell
# Inspecionar o piloto: 23 perguntas, B0/R0 e dois modelos
.\.venv\Scripts\python.exe scripts\rag_experiments.py plan --profile pilot

# Após rever/adicionar fontes: recolher documentos e criar índices
.\.venv\Scripts\python.exe scripts\rag_experiments.py prepare

# Verificação funcional; estes resultados não servem para selecionar parâmetros
.\.venv\Scripts\python.exe scripts\rag_experiments.py run --profile pilot --execute

# Exploração das nove configurações no treino e comparação com B0
.\.venv\Scripts\python.exe scripts\rag_experiments.py run --split train --execute
.\.venv\Scripts\python.exe scripts\rag_experiments.py summarize --split train
.\.venv\Scripts\python.exe scripts\rag_experiments.py select

# Teste apenas com B0 e a configuração selecionada para cada modelo
.\.venv\Scripts\python.exe scripts\rag_experiments.py run --split test --execute
.\.venv\Scripts\python.exe scripts\rag_experiments.py summarize --split test

# Exportar a amostra, preencher relevance com 0/1 e só depois pontuar
.\.venv\Scripts\python.exe scripts\rag_experiments.py export-retrieval
.\.venv\Scripts\python.exe scripts\rag_experiments.py score-retrieval
```

`configs/rag_experiments.json` define B0 (sem RAG), R0 (denso: k=3, 256 palavras, sobreposição 32), k=1/5, excertos de 128/512 palavras, sobreposição zero, TF-IDF e fusão híbrida RRF. `--profile extended` acrescenta orçamentos de 4000/12000 caracteres e a ablação apenas Wikipédia; as runs alargadas estão desativadas por omissão, mas `prepare` deixa os índices correspondentes preparados. O orçamento normal é 8000 caracteres, contando cabeçalhos; caracteres/palavras não são tokens. O número de excertos efetivamente enviado e a truncagem são registados.

`--configs B0 R0 R6` limita as runs de treino; `--stage generate|judge|score|analyze` permite executar fases separadas. `select` exige resultados completos do perfil escolhido e usa Judge médio nas perguntas válidas comuns, com desempate por BERTScore e ID. Os identificadores das perguntas usadas são registados. O teste não aceita escolha manual de configurações. Temperatura 0 e seed 42 reduzem a variabilidade, sem garantir determinismo absoluto. Num corpus sem evidência o RAG pode abster-se, ao contrário da baseline; esta diferença de política deve ser reconhecida no relatório.

Resultados em `results/rag/multifonte-v1/`: previsões com proveniência por run, `summaries/train/` e `summaries/test/` com CSV/LaTeX/gráficos e `retrieval_evaluation/annotations.csv` para anotação humana. Precisão@k e MRR@k só são calculados após anotação completa da amostra; não se estima Recall global sem referências de recuperação completas. Latências incluem efeitos de cache, registados separadamente. Os intervalos por tema devem ser interpretados com cautela quando `n<30`.

Documentos, snapshots, falhas, cobertura e índices ficam em `data/rag/` e não são versionados. Falhas de recolha ou cobertura mínima insuficiente bloqueiam as runs completas; consultar `corpus.json`/`coverage.csv`, corrigir as fontes e repetir `prepare`. Depois de uma preparação concluída, alterações a código, configuração, modelos ou dados exigem outro `--suite` em todos os comandos. Não há atualização silenciosa do corpus nem reutilização de resultados incompatíveis.

O relatório apresenta os resultados completos de `principal-ptpt`, com BERTScore calculado usando Albertina a partir das previsões e dos vereditos de `principal`. Os resultados históricos diretamente em `results/` são distintos e não têm proveniência suficiente para confirmar o prompt do juiz.

## Meta 3: otimização por DOE

A otimização está agora integrada no pipeline RAG principal através de `main.py rag optimize`:

```powershell
# Só leitura: não recolhe fontes, não chama modelos, não escreve resultados
python main.py rag optimize --optimize-command plan

# Recolha validada, piloto B0/R0 e, se válido, o plano DOE
python main.py rag optimize --optimize-command start --execute

# Consultar estado da campanha
python main.py rag optimize --optimize-command status

# Pedidos cooperativos; resume relança um processo independente
python main.py rag optimize --optimize-command pause
python main.py rag optimize --optimize-command resume --execute --background
python main.py rag optimize --optimize-command stop

# Encerramento antecipado explícito, com seleção e teste dos confirmados
python main.py rag optimize --optimize-command finalize --execute --background

# Com o worker parado: regenerar exports e pontuar anotações completas
python main.py rag optimize --optimize-command summarize

# Em modo offline, sem rede nem modelos
python main.py rag optimize --optimize-command plan --simulate
```

Equivalentemente, o percurso `scripts/rag_optimize.py` mantém a bateria fixa operacional com a mesma interface de comandos. A configuração está em `configs/rag_optimization.json`. O espaço completo tem 324 candidatos RAG por modelo (dense/TF-IDF/hybrid, k=1/3/5/8, excertos de 128/256/512 palavras, sobreposição 0/32/64 e contexto de 4000/8000/12000 caracteres), mas a otimização não o percorre. O plano é um DOE de resolução IV (`D=ABC`): 24 pontos extremos, três centros operacionais e cinco pontos OFAT, 32 configurações distintas, por ordem aleatória com seed 42. As interações `AB=CD`, `AC=BD`, `AD=BC` são confundidas; os efeitos exportados são exploratórios.

Usar `--campaign nome-novo` em todos os comandos para separar campanhas. Caminhos personalizados (`--config`, `--train`, `--test`, `--rag-dir`, `--output-dir`) devem ser repetidos na retoma. Alterações a código, dados, catálogo, dependências ou digests depois do congelamento exigem outra campanha. Não editar TSV, prompts, referências ou fontes para melhorar uma campanha já iniciada. Falhas de fontes ficam em `artifacts/rag/corpora/<hash>/corpus.json` e `coverage.csv`; resolver os URLs antes do congelamento, sem contornar robots.txt ou eliminar temas.

O piloto usa uma pergunta por tema e a triagem duas, ambas apenas do treino. Cada ponto do DOE é avaliado nessa triagem. B0/R0 e os três melhores pontos da triagem são confirmados no treino completo. O vencedor é o melhor **confirmado**, por Judge, BERTScore e ID. Repetições reutilizam checkpoints e não contam como experiências novas. O teste não entra na pesquisa.

A paragem normal ocorre quando o plano está avaliado e os promovidos confirmados, ou por limite opcional de horas. Não há limite de horas por omissão. Não há lotes adaptativos nem propostas fora do plano. Só a conclusão normal ou `finalize` congelam a seleção e avaliam B0+vencedor de cada modelo no teste, uma vez. `finalize` exige já um candidato confirmado. `pause` e `stop` são retomáveis e não disparam o teste. Se o limite de horas chegar antes de haver candidatos confirmados para todos os modelos, o worker pausa com diagnóstico em vez de inventar vencedores. Após iniciar o teste não é possível voltar a otimizar a mesma campanha. Três falhas persistentes pausam com causa visível; incompatibilidades de proveniência bloqueiam imediatamente.

### Operação, custos e recuperação

O processo Windows é independente do IDE, com bloqueio exclusivo do SO, PID, heartbeat a cada cinco segundos e `worker.log` persistente. `status` mostra fase, modelo, candidato, progresso da fase, melhor confirmado/paciência e estimativa de um candidato completo a partir do piloto, sem prever antecipadamente quantos lotes serão necessários. Consultar também `worker_lock`: um PID/heartbeat antigo não prova que o worker continua vivo. Pausa/paragem são verificadas entre perguntas, tentativas e batches; uma chamada em curso é guardada antes de sair. O timeout HTTP de inferência é 600 s por tentativa (mais eventuais tempos de ligação/limpeza); o timeout de socket não é um prazo absoluto se o servidor continuar a enviar dados. Recolha tem timeout de 30 s por pedido e redirecionamentos limitados. BERTScore CPU/compilação de índice podem prolongar a espera até ao ponto de controlo seguinte. Não terminar à força para uma pausa normal.

A campanha exige alimentação elétrica e pelo menos 10 GiB livres. O pedido temporário de prevenção de suspensão só dura enquanto o worker está ativo; não muda o plano de energia, não impede encerramentos e não instala arranque automático. Há uma inferência de cada vez; só os modelos carregados pelo worker são descarregados, protegendo os residentes no início. Albertina corre em CPU; não é instalado CUDA. O custo pode ser elevado: 32 pontos de triagem em cada um dos dois modelos, além de B0/R0 e de até três confirmações no treino completo. Há geração e julgamento por pergunta (até três outputs de juiz, cada pedido com retentativas HTTP limitadas), embeddings, memória dos índices e BERTScore. A GPU de 8 GB pode exigir offload gerido pelo Ollama; não são alterados parâmetros silenciosamente para contornar falta de memória.

Resultados em `results/rag/<campanha>/`: manifesto imutável `campaign.json`, estado `state.json`, checkpoints transacionais `checkpoints.sqlite3`, caches por candidato, manifestos/tabelas separados por fase e `selection.json` congelado. Previsões, julgamentos e BERTScore são guardados por pergunta; uma chamada interrompida antes de persistir pode repetir-se. As caches de inferência exigem modelo/digest, mensagens e opções idênticos, preservando metadados de recuperação específicos do candidato. Não copiar apenas tabelas para tentar retomar: preservar toda a pasta local e os índices/snapshots. Fazer cópias com o worker parado; evitar sincronizar SQLite em escrita entre PCs.

`exports/` contém inventário de candidatos não avaliados/provisórios/completos/falhados, rankings `screen`/`full`, DOE, efeitos exploratórios, evolução, custos e comparação com B0. Médias da triagem não são misturadas com confirmação/teste. Diferenças e IC bootstrap a 95% são emparelhados por pergunta/modelo, incluindo tema, autor e HUM/LLM. Tokens/latências de inferências reutilizadas são identificados; `retrieval_prefetch_seconds` contém o custo de recuperação prévia, separado da leitura cacheada durante a geração. Um resultado baixo não implica falha técnica.

Na conclusão exporta-se `retrieval_evaluation/annotations.csv`: duas perguntas de treino por tema, para R0 e vencedores. Preencher apenas `relevance` com 0/1; repetir `summarize` calcula Precisão@k/MRR@k só quando a anotação estiver completa, preservando o ficheiro humano. Esta tarefa continua pendente para a entrega, embora não bloqueie a otimização. O juiz automático não substitui a relevância humana.

### Relatório e checklist do enunciado

`relatorio/main.tex` aceita `metaSelecionada=3`; `relatorio/meta3/main.tex` contém metodologia e pendências, com cabeçalho compacto. Não altera os textos das Metas 1/2. O relatório importa apenas `exports/final.tex` da campanha selecionada; resultados provisórios, discussão e conclusões não são escritos pelo worker. A comparação controlada usa nova B0 nas mesmas 91 perguntas de teste, não a média histórica das 453. Assinalam-se duplicações e a utilização anterior do teste na Meta 2.

- [x] Implementação de corpus externo, base vetorial e mesmos dois LLMs.
- [x] Variação de parâmetros, seleção só no treino e comparação emparelhada.
- [x] Avaliação de respostas e exportação para relevância humana.
- [ ] Recolha/piloto/campanha reais concluídos e documentados.
- [ ] Anotação humana completa, resultados, análise de erros e conclusões revistas.
- [ ] Revisão final do limite de sete páginas de corpo, referências e entrega sem pesos.

Verificar código e compilar as três metas sem sobrescrever PDFs anteriores:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Os PDFs e logs de verificação ficam em `relatorio/build/meta1`, `meta2` e `meta3`; o script verifica o limite do corpo da Meta 3. A assistência da presente extensão por Qoder e os pedidos conhecidos são declarados no relatório, sem inventar um histórico integral de prompts.

## Uso de ferramentas de assistência

O código, os testes e o relatório foram desenvolvidos com apoio do GitHub Copilot, no IDE, ao longo de muitos pedidos iterativos. A IA foi usada para a estrutura inicial do pipeline e dos módulos e como auxílio na validação dos resultados e dos erros; as decisões finais sobre o que alterar ou manter foram sempre tomadas pelo autor. O registo completo e ordenado dos pedidos não foi arquivado; por isso, não é possível determinar com exatidão todas as decisões individuais nem reproduzir a sequência integral de prompts. As sugestões foram executadas, comparadas com os dados e verificadas pela suite de testes; cada decisão apresentada é da responsabilidade do autor.
