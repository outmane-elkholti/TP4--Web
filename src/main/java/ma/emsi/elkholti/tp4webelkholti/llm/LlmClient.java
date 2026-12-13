package ma.emsi.elkholti.tp4webelkholti.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.query.transformer.QueryTransformer;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import jakarta.enterprise.context.Dependent;

import java.io.Serializable;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Dependent
public class LlmClient implements Serializable {

    private String systemRole;
    private Assistant assistant;
    private ChatMemory chatMemory;

    public LlmClient() {

        String llmKey = System.getenv("GEMINI_KEY");

        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(llmKey)
                .modelName("gemini-3.5-flash-lite")
                .logRequests(true)
                .logResponses(true)
                .build();

        // Phase 1 : Enregistrement des embeddings

        EmbeddingModel embeddingModel =
                new AllMiniLmL6V2EmbeddingModel();

        EmbeddingStore<TextSegment> embeddingStore1 =
                creerEmbeddingStore("rag.pdf", embeddingModel);

        EmbeddingStore<TextSegment> embeddingStore2 =
                creerEmbeddingStore("mobile.pdf", embeddingModel);

        // Phase 2 : Utilisation des embeddings

        ContentRetriever contentRetriever1 =
                creerContentRetriever(embeddingStore1, embeddingModel);

        ContentRetriever contentRetriever2 =
                creerContentRetriever(embeddingStore2, embeddingModel);

        // Descriptions associees aux ContentRetrievers

        Map<ContentRetriever, String> descriptions = new HashMap<>();

        descriptions.put(contentRetriever1,
                "Intelligence artificielle, fine-tuning et RAG");

        descriptions.put(contentRetriever2,
                "Developpement mobile, Android, Kotlin et Jetpack Compose");

        // Fonctionnalite 1 : Routage

        QueryRouter queryRouter =
                new LanguageModelQueryRouter(model, descriptions);

        // Fonctionnalite 2 : Transformation de la question

        QueryTransformer queryTransformer =
                CompressingQueryTransformer.builder()
                        .chatModel(model)
                        .build();

        RetrievalAugmentor retrievalAugmentor =
                DefaultRetrievalAugmentor.builder()
                        .queryTransformer(queryTransformer)
                        .queryRouter(queryRouter)
                        .build();

        this.chatMemory =
                MessageWindowChatMemory.withMaxMessages(20);

        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    private static EmbeddingStore<TextSegment> creerEmbeddingStore(
            String nomDocument, EmbeddingModel embeddingModel) {

        DocumentParser documentParser =
                new ApacheTikaDocumentParser();

        Document document = ClassPathDocumentLoader.loadDocument(
                nomDocument, documentParser);

        DocumentSplitter splitter =
                DocumentSplitters.recursive(600, 0);

        List<TextSegment> segments = splitter.split(document);

        Response<List<Embedding>> response =
                embeddingModel.embedAll(segments);

        List<Embedding> listeEmbedding = response.content();

        EmbeddingStore<TextSegment> embeddingStore =
                new InMemoryEmbeddingStore<>();

        embeddingStore.addAll(listeEmbedding, segments);

        return embeddingStore;
    }

    private static ContentRetriever creerContentRetriever(
            EmbeddingStore<TextSegment> embeddingStore,
            EmbeddingModel embeddingModel) {

        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    public void setSystemRole(String systemRole) {

        this.systemRole = systemRole;
        this.chatMemory.clear();

        if (systemRole != null && !systemRole.isBlank()) {
            this.chatMemory.add(SystemMessage.from(systemRole));
        }
    }

    public String chat(String prompt) {

        return this.assistant.chat(prompt);
    }
}