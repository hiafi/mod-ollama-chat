-- Personality templates: how a bot types (style) apart from what it likes to talk about (interests, brought in when a
-- message contains one of the comma-separated interest_keywords, or now and then), and its share in the random
-- assignment (weight). A row with an empty style keeps using its whole prompt.
ALTER TABLE `mod_ollama_chat_personality_templates`
  ADD COLUMN `style` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `interests` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `interest_keywords` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `weight` INT UNSIGNED NOT NULL DEFAULT 100;

-- 1 = set by hand with .ollama personality set; a re-roll leaves it alone.
ALTER TABLE `mod_ollama_chat_personality`
  ADD COLUMN `manual` TINYINT(1) NOT NULL DEFAULT 0;
