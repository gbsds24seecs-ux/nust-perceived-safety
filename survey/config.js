// Survey settings. The only file to edit when going live.
window.SURVEY_CONFIG = {
  // false: every response goes to the TEST form, whatever the link says.
  // Set to true only after the real photos are in and the pilot passed.
  LIVE: true,

  // true: the page shows a 'survey closed' message instead of the survey (set 14 Dec 2026).
  CLOSED: true,

  // Google Form endpoints: .../formResponse and the entry id of the one long-answer question.
  FORM_LIVE: { url: 'https://docs.google.com/forms/d/e/1FAIpQLSdx6mEqoRBqufx-AlciXdeiamZYF5Bhmgjft8gw9lvmGVTy5Q/formResponse', entry: 'entry.680840664' },
  FORM_TEST: { url: 'https://docs.google.com/forms/d/e/1FAIpQLSftVTzhrK9IW38nLYn5-2EvY4mXfrSCV23QABcqJiJe5KsxKw/formResponse', entry: 'entry.1390797754' },

  PER_RATER: 60,       // photos per rater (capped at the number of locations); never both photos of one spot
  SAVE_EVERY: 10,      // send a progress snapshot every N ratings
  WAVE: 1,             // 1 = main survey, 3 = fresh-photo validation
  PAGE_VERSION: 'v1.0',

  ATTENTION: [
    { id: 'AC1', src: 'attention/ac1.jpg', expect: 2 },
    { id: 'AC2', src: 'attention/ac2.jpg', expect: 4 }
  ],

  CONTACT: 'the CS 419 project team, SEECS, NUST'
};
