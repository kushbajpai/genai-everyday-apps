package dev.kushbajpai.spendwise.web;

import static org.hamcrest.Matchers.hasSize;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.patch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import dev.kushbajpai.spendwise.ai.AiException;
import dev.kushbajpai.spendwise.ai.BudgetAdvisor;
import dev.kushbajpai.spendwise.ai.BudgetInsights;
import dev.kushbajpai.spendwise.ai.ExtractedTransaction;
import dev.kushbajpai.spendwise.ai.TransactionExtractor;
import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.TransactionRepository;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.time.Clock;
import java.time.Instant;
import java.time.LocalDate;
import java.time.ZoneOffset;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.TestConfiguration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Primary;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
class ApiIntegrationTest {

    @TestConfiguration
    static class FixedClock {
        @Bean
        @Primary
        Clock testClock() {
            return Clock.fixed(Instant.parse("2026-10-12T10:00:00Z"), ZoneOffset.UTC);
        }
    }

    @Autowired MockMvc mvc;
    @Autowired TransactionRepository repository;
    @MockitoBean TransactionExtractor extractor;
    @MockitoBean BudgetAdvisor advisor;

    private static final LocalDate TODAY = LocalDate.parse("2026-10-12");
    private static final String SMS = """
            {"text": "Rs.649 debited from A/c XX12 for NETFLIX on 03-10-26. Rs.249 spent at Swiggy on 05-10-26."}
            """;

    @BeforeEach
    void setUp() {
        repository.deleteAll();
        when(extractor.fromText(anyString(), eq(TODAY))).thenReturn(List.of(
                new ExtractedTransaction("2026-10-03", "NETFLIX", 649, "INR", Category.SUBSCRIPTIONS, TransactionType.DEBIT),
                new ExtractedTransaction("2026-10-05", "Swiggy", 249, "INR", Category.DINING, TransactionType.DEBIT),
                new ExtractedTransaction("not-a-date", "Bad", 1, "INR", Category.OTHER, TransactionType.DEBIT)));
    }

    @Test
    void importIsValidatedAndIdempotent() throws Exception {
        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content(SMS))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.imported", hasSize(2)))
                .andExpect(jsonPath("$.duplicates").value(0))
                .andExpect(jsonPath("$.rejected", hasSize(1)));

        // Pasting the same messages again must not double count.
        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content(SMS))
                .andExpect(jsonPath("$.imported", hasSize(0)))
                .andExpect(jsonPath("$.duplicates").value(2));

        mvc.perform(get("/api/transactions").param("month", "2026-10"))
                .andExpect(jsonPath("$", hasSize(2)))
                .andExpect(jsonPath("$[0].merchantKey").value("SWIGGY"));

        mvc.perform(get("/api/summary").param("month", "2026-10"))
                .andExpect(jsonPath("$.currency").value("INR"))
                .andExpect(jsonPath("$.totalSpent").value(898.0))
                .andExpect(jsonPath("$.categories[0].category").value("SUBSCRIPTIONS"));
    }

    @Test
    void userCanRecategoriseAndDelete() throws Exception {
        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content(SMS));
        long id = repository.findAll().get(0).getId();

        mvc.perform(patch("/api/transactions/" + id).contentType(MediaType.APPLICATION_JSON)
                        .content("{\"category\":\"ENTERTAINMENT\"}"))
                .andExpect(jsonPath("$.category").value("ENTERTAINMENT"));
        mvc.perform(delete("/api/transactions/" + id)).andExpect(status().isNoContent());
        mvc.perform(delete("/api/transactions/" + id)).andExpect(status().isNotFound());
    }

    @Test
    void insightsUseAdvisorAndRequireData() throws Exception {
        mvc.perform(get("/api/insights").param("month", "2026-10")).andExpect(status().isBadRequest());

        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content(SMS));
        when(advisor.advise(any(), any())).thenReturn(new BudgetInsights("Solid month.",
                List.of(new BudgetInsights.Tip("Review Netflix", "It is 72% of spending.", 649))));

        mvc.perform(get("/api/insights").param("month", "2026-10"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.tips[0].title").value("Review Netflix"));
    }

    @Test
    void aiFailuresBecomeProblemDetails() throws Exception {
        when(extractor.fromText(anyString(), any())).thenThrow(new AiException("busy", true, null));
        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content(SMS))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.detail").value("busy"))
                .andExpect(jsonPath("$.retryable").value(true));
    }

    @Test
    void rejectsBadInputBeforeCallingTheModel() throws Exception {
        mvc.perform(post("/api/import/text").contentType(MediaType.APPLICATION_JSON).content("{\"text\":\"\"}"))
                .andExpect(status().isBadRequest());
        mvc.perform(multipart("/api/import/receipt")
                        .file(new MockMultipartFile("file", "r.pdf", "application/pdf", new byte[] {1})))
                .andExpect(status().isBadRequest());
        verifyNoInteractions(extractor);
    }
}
