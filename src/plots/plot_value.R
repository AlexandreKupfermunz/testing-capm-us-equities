library(ggplot2)

data <- read.csv("results/tables/alpha_bm.csv")
data$alpha_pct <- 100 * data$alpha

extremes <- data[data$ticker %in% c("BRK", "ONE", "F", "MSFT", "ICGE", "CMGI", "QCOM"), ]

p <- ggplot(data, aes(x = log_bm, y = alpha_pct)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  geom_point(colour = "grey30") +
  geom_smooth(method = "lm", formula = y ~ x, se = TRUE, colour = "black", fill = "grey75") +
  geom_text(data = extremes, aes(label = ticker), vjust = -0.7, size = 3) +
  labs(x = "log book-to-market (December 1999)",
       y = "CAPM alpha (% per month, 2000-2024)") +
  theme_bw()

ggsave("results/figures/alpha_bm.png", p, width = 7, height = 4.5, dpi = 300)