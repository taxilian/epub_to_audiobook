import logging
import re
from typing import List, Tuple

import ebooklib
from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag
from ebooklib import epub

from audiobook_generator.book_parsers.base_book_parser import BaseBookParser
from audiobook_generator.config.general_config import GeneralConfig

logger = logging.getLogger(__name__)


def extract_text_with_formatting(soup) -> str:
    SKIP_TAGS = {'script', 'style', 'head', 'meta', 'link', 'title', 'noscript', 'iframe', 'object', 'embed'}
    BLOCK_TAGS = {'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'div', 'section', 'article', 'li', 'td', 'th', 'blockquote', 'pre'}
    END_PUNCTUATION = {'.', '!', '?', ':', ';', '"', "'", ')', ']', '}', '…', '...'}

    def ends_with_punctuation(text: str) -> bool:
        stripped = text.rstrip()
        if not stripped:
            return False
        # Don't add period if already ends with @BRK# (it's a marker, not text)
        if stripped.endswith('@BRK#'):
            return True
        return stripped[-1] in END_PUNCTUATION or stripped[-3:] == '...'

    def consolidate_breaks(text: str) -> str:
        """Replace multiple consecutive @BRK# with single @BRK#."""
        import re
        # Replace 2+ consecutive @BRK# with single @BRK#
        return re.sub(r'(@BRK#\s*){2,}', '@BRK# ', text)
    
    def process_element(elem, in_emphasis=False, in_strong=False):
        if isinstance(elem, NavigableString):
            text = str(elem)
            if text.strip() == "":
                return ""
            return text
        
        if not isinstance(elem, Tag):
            return ""
        
        if elem.name in SKIP_TAGS:
            return ""
        
        if elem.name in ['em', 'i']:
            return "*" + process_children(elem, in_emphasis=True, in_strong=in_strong) + "*"
        elif elem.name in ['strong', 'b']:
            return "*" + process_children(elem, in_emphasis=in_emphasis, in_strong=True) + "*"
        elif elem.name in BLOCK_TAGS:
            content = process_children(elem, in_emphasis=False, in_strong=False)
            content = content.strip()
            if not content:
                return ""
            if not ends_with_punctuation(content):
                content += "."
            return content + " @BRK#"
        elif elem.name == 'br':
            return " @BRK#"
        elif elem.name in ['span', 'a']:
            return process_children(elem, in_emphasis=in_emphasis, in_strong=in_strong)
        else:
            return process_children(elem, in_emphasis=in_emphasis, in_strong=in_strong)
    
    def process_children(parent, in_emphasis=False, in_strong=False):
        result = []
        for child in parent.children:
            text = process_element(child, in_emphasis, in_strong)
            if text:
                result.append(text)
        return "".join(result)
    
    body = soup.find('body')
    if body:
        text = process_children(body)
    else:
        text = process_children(soup)
    
    text = re.sub(r'[ \t]+', ' ', text)
    text = consolidate_breaks(text)
    
    return text.strip()


class EpubBookParser(BaseBookParser):
    def __init__(self, config: GeneralConfig):
        super().__init__(config)
        self.book = epub.read_epub(self.config.input_file, {"ignore_ncx": True})

    def __str__(self) -> str:
        return super().__str__()

    def validate_config(self):
        if self.config.input_file is None:
            raise ValueError("Epub Parser: Input file cannot be empty")
        if not self.config.input_file.endswith(".epub"):
            raise ValueError(f"Epub Parser: Unsupported file format: {self.config.input_file}")

    def get_book(self):
        return self.book

    def get_book_title(self) -> str:
        if self.book.get_metadata('DC', 'title'):
            return self.book.get_metadata("DC", "title")[0][0]
        return "Untitled"

    def get_book_author(self) -> str:
        if self.book.get_metadata('DC', 'creator'):
            return self.book.get_metadata("DC", "creator")[0][0]
        return "Unknown"

    def get_chapters(self, break_string) -> List[Tuple[str, str]]:
        chapters = []
        search_and_replaces = self.get_search_and_replaces()
        for item in self.book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            content = item.get_content()
            soup = BeautifulSoup(content, "lxml-xml")
            
            # Use new extraction that preserves formatting
            raw = extract_text_with_formatting(soup)
            logger.debug(f"Raw text: <{raw[:]}>")

            # Replace excessive whitespaces and newline characters based on the mode
            # Note: @BRK# markers are preserved from the extraction
            if self.config.newline_mode == "single":
                cleaned_text = re.sub(r"[\n]+", break_string, raw.strip())
            elif self.config.newline_mode == "double":
                cleaned_text = re.sub(r"[\n]{2,}", break_string, raw.strip())
            elif self.config.newline_mode == "none":
                cleaned_text = re.sub(r"[\n]+", " ", raw.strip())
            else:
                raise ValueError(f"Invalid newline mode: {self.config.newline_mode}")

            logger.debug(f"Cleaned text step 1: <{cleaned_text[:]}>")
            # Don't collapse @BRK# markers, only regular whitespace
            cleaned_text = re.sub(r"(?<!@BRK)[ \t]+", " ", cleaned_text)
            logger.debug(f"Cleaned text step 2: <{cleaned_text[:100]}>")

            # Removes end-note numbers
            if self.config.remove_endnotes:
                cleaned_text = re.sub(r'(?<=[a-zA-Z.,!?;”")])\d+', "", cleaned_text)
                logger.debug(f"Cleaned text step 4: <{cleaned_text[:100]}>")

            # Removes references numbers like [1] or [2.3]
            if self.config.remove_reference_numbers:
                cleaned_text = re.sub(r'\[\d+(\.\d+)?\]', '', cleaned_text)
                logger.debug(f"Cleaned text step 4.1 (removed brackets): <{cleaned_text[:100]}>")

            # Does user defined search and replaces
            for search_and_replace in search_and_replaces:
                cleaned_text = re.sub(search_and_replace['search'], search_and_replace['replace'], cleaned_text)
            logger.debug(f"Cleaned text step 5: <{cleaned_text[:100]}>")

            # Get proper chapter title
            if self.config.title_mode == "auto":
                title = ""
                title_levels = ['title', 'h1', 'h2', 'h3']
                for level in title_levels:
                    if soup.find(level):
                        title = soup.find(level).text
                        break
                if title.strip() == "" or re.match(r'^\d{1,3}$',title) is not None:
                    title = cleaned_text[:60]
            elif self.config.title_mode == "tag_text":
                title = ""
                title_levels = ['title', 'h1', 'h2', 'h3']
                for level in title_levels:
                    if soup.find(level):
                        title = soup.find(level).text
                        break
                if title.strip() == "":
                    title = "<blank>"
            elif self.config.title_mode == "first_few":
                title = cleaned_text[:60]
            else:
                raise ValueError("Unsupported title_mode")
            logger.debug(f"Raw title: <{title}>")
            title = self._sanitize_title(title, break_string)
            logger.debug(f"Sanitized title: <{title}>")

            chapters.append((title, cleaned_text))
            soup.decompose()
        return chapters

    def get_search_and_replaces(self):
        search_and_replaces = []
        if self.config.search_and_replace_file:
            with open(self.config.search_and_replace_file) as fp:
                search_and_replace_content = fp.readlines()
                for search_and_replace in search_and_replace_content:
                    if '==' in search_and_replace and not search_and_replace.startswith('==') and not search_and_replace.endswith('==') and not search_and_replace.startswith('#'):
                        search_and_replaces = search_and_replaces + [ {'search': r"{}".format(search_and_replace.split('==')[0]), 'replace': r"{}".format(search_and_replace.split('==')[1][:-1])} ]
        return search_and_replaces

    @staticmethod
    def _sanitize_title(title, break_string) -> str:
        # replace MAGIC_BREAK_STRING with a blank space
        # strip incase leading bank is missing
        title = title.replace(break_string, " ")
        sanitized_title = re.sub(r"[^\w\s]", "", title, flags=re.UNICODE)
        sanitized_title = re.sub(r"\s+", "_", sanitized_title.strip())
        return sanitized_title
