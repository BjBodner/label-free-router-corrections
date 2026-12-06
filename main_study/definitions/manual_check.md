# Manual check of LLM-drafted definitions

**For Benjy.** Section A is the pre-registered 10% random sample (seed 20261130). Section B lists the intents the drafting model itself flagged as uncertain. For each one, tick ✅ to keep it as is, or write a correction. Then I log your corrections in `PROTOCOL.md` and freeze the files.

Things to check: does it match what the intent really covers? Did noisy training examples pull it off course? Does it hint at, or contrast with, a sibling intent?

## clinc150 (150 intents)

### A. Random 10% sample (15)

- [ ] **accept_reservations**
  - short: The user asks whether a particular restaurant takes advance table bookings from customers.
  - long: The user wants to know if a named restaurant or eatery allows diners to book a table ahead of time. Typical requests ask whether a chain or local place accepts bookings, or where to find booking information for it. The scope covers questions about a venue's booking policy.
  - training examples shown to the writer: _where can i find jimmy john's reservations; do they take reservations at bjs; do they take reservations at arby's_
  - verdict: 

- [ ] **food_last**
  - short: The user asks how long a food stays good or safe to eat when stored.
  - long: The user wants to know the shelf life of a food, whether in the freezer, fridge or on the counter, and whether leftovers are still safe to consume. Requests name a food and a storage method or a day it was prepared. The scope covers food storage duration and spoilage.
  - training examples shown to the writer: _tell me how long can i keep pizza in the freezer for before it goes bad; is it still safe to consume the cake she backed last thursday; how long can i keep fish in the freezer before it gets ruined_
  - verdict: 

- [ ] **insurance**
  - short: The user asks about the details or coverage of their current insurance plan.
  - long: The user wants to learn what kind of insurance plan they have and what benefits it provides, often for health coverage. Phrasings ask about covered services or which plan they are enrolled in. The scope covers information about an existing policy.
  - training examples shown to the writer: _i would like to know all of the covered benefits that are given by my health care plan; what kind of insurance plan am i enrolled in, please; what benefits does my health coverage give me_
  - verdict: 

- [ ] **international_fees**
  - short: The user asks whether using their bank card abroad or at foreign machines carries extra charges.
  - long: The user wants to know about fees that apply when using a debit or credit card in another country or at a cash machine away from home. Requests name a bank, a card and a destination. The scope covers surcharges on overseas or out-of-network card use.
  - training examples shown to the writer: _how much is the atm fee for my boa card in orlando, fl; is there any transaction fees on my citibank card if used in spain; will i get a fee for international transactions with my visa card_
  - verdict: 

- [ ] **last_maintenance**
  - short: The user asks when their car was last serviced or repaired.
  - long: The user wants to recall the date of the most recent time their vehicle was taken for service or fixed. Phrasings ask how long ago the car was at the shop. The scope covers looking up past maintenance history of the user's car.
  - training examples shown to the writer: _how long ago was my car last in the shop; so when was car in shop; when did i last have my car fixed_
  - verdict: 

- [ ] **meal_suggestion**
  - short: The user asks the assistant to recommend something to cook or eat for a meal.
  - long: The user wants ideas for what to prepare, often for dinner, sometimes from a particular cuisine. Phrasings ask for a suggestion of food or a dish from a country. The scope covers recommending meals to make. Such requests usually come from someone undecided about what to eat who wants a creative idea.
  - training examples shown to the writer: _suggest food from italy to me; i want you to give me a suggestion for what to make for dinner; i would love an italian meal suggestion_
  - verdict: 

- [ ] **next_song**
  - short: The user asks the assistant to skip to the following track being played.
  - long: The user is listening to music and wants playback to advance to the next track in the queue or playlist. Phrasings are brief commands to play the following piece. The scope covers skipping forward during audio playback. Such commands are typically given hands-free while music is already playing, perhaps because the current piece is unwanted.
  - training examples shown to the writer: _please play the next song; i want you to play the next song on this playlist; the next song should be played_
  - verdict: 

- [ ] **play_music**
  - short: The user asks the assistant to start playing songs, a playlist or an artist's music.
  - long: The user wants audio played, naming an artist, a particular song or simply a saved playlist. Phrasings are short commands to start the music. The scope covers beginning music playback. Such commands usually come from a user who wants entertainment right away, either by artist, song title or a saved collection.
  - training examples shown to the writer: _start my playlist; play music by the beatles; please play 1979 by the smashing pumpkins_
  - verdict: 

- [ ] **pto_request**
  - short: The user asks to submit or learn how to submit a request for paid time off.
  - long: The user wants to request leave from work for specific dates, or asks what the process is. Phrasings ask to put in a request for certain days. The scope covers filing vacation or leave requests. Such requests usually come from an employee who wants to take leave and either wants the assistant to file it or explain the steps.
  - training examples shown to the writer: _what do i do to request a vacation; i need to put in a pto request for march 4 to march 6; put in a pto request for me i want it for the ninth and the tenth of august_
  - verdict: 

- [ ] **restaurant_suggestion**
  - short: The user asks the assistant to recommend places to eat nearby or in a city.
  - long: The user wants suggestions of restaurants of a certain cuisine, either around them or in a named city. Phrasings ask for good places or whether one of a type exists nearby. The scope covers recommending dining venues. Such requests usually come from someone hungry or visiting who wants options matching a cuisine and location without naming one in advance.
  - training examples shown to the writer: _is there a barbecue restaurant around here; where are some good thai restaurants in las vegas; i need suggestions for good thai restaurants in las vegas_
  - verdict: 

- [ ] **schedule_meeting**
  - short: The user asks the assistant to set up a meeting with a person at a time.
  - long: The user wants a meeting arranged with a colleague or in a particular room, giving a time or day. Phrasings ask to schedule or put in a meeting. The scope covers creating new meeting appointments. Such requests usually come from a professional who wants the assistant to find a slot and reserve a space or invite a colleague.
  - training examples shown to the writer: _i need to schedule a meeting with mae at 5pm; can you schedule a meeting with george for 4; can you put in a meeting for the blue room on friday_
  - verdict: 

- [ ] **todo_list**
  - short: The user asks what tasks are on their to-do list.
  - long: The user wants to hear the items on their task list or check whether a specific task is recorded. Phrasings ask to read the list or whether something is on it. The scope covers reading the existing task list. Such requests usually come from a user planning their day who wants to hear the chores and tasks they have previously recorded.
  - training examples shown to the writer: _did i create a task to clean the gutters on my list; i need to hear my todo list; do my task list have call kath on it_
  - verdict: 

- [ ] **transactions**
  - short: The user asks to see recent purchases or activity on their card or account.
  - long: The user wants a list of the latest transactions on a card, or to view a statement. Phrasings ask what their recent charges are. The scope covers reviewing recent transaction records. Such requests usually come from a user checking for charges they recognize or want to review, covering recent purchases and payments.
  - training examples shown to the writer: _whats my recent transactions on my card; show my transaction statement; on my card what all are my latest transactions_
  - verdict: 

- [ ] **travel_suggestion**
  - short: The user asks for ideas of things to see or do at a destination.
  - long: The user wants recommendations for activities, attractions or places to visit, in a city or for a kind of scenery. Phrasings ask what to do somewhere. The scope covers tourism suggestions. Such requests usually come from a tourist or planner who wants sightseeing ideas without having chosen specific attractions in advance.
  - training examples shown to the writer: _please suggest some fun tourist activities in tokyo; what are some things to do in portland; where's a good place to go if i want to see mountains_
  - verdict: 

- [ ] **whisper_mode**
  - short: The user asks the assistant to speak in a quiet whispering voice.
  - long: The user wants the assistant to lower its voice to a whisper, perhaps to avoid disturbing others. Phrasings ask to whisper or switch to that voice mode. The scope covers enabling quiet whisper speech. Such requests usually come from a user in a quiet setting, such as a bedroom or library, who wants discreet replies.
  - training examples shown to the writer: _let's whisper; i want whisper mode; go to the whisper voice_
  - verdict: 

### B. Flagged by the writer (12 not already in A)

- [ ] **maybe**
  - short: The user expresses uncertainty and cannot give a definite answer.
  - long: The user answers a question without committing, saying they are unsure or that it could go either way. Phrasings convey doubt or indecision. The scope covers non-committal replies that are neither agreement nor refusal. Such replies often follow a question the user cannot or does not want to settle yet, and expect the assistant to accept the ambiguity.
  - training examples shown to the writer: _cant say; maybe one, maybe the other; i don't know for sure_
  - verdict: 

- [ ] **no**
  - short: The user answers negatively, declining or denying what was asked.
  - long: The user gives a negative reply to a question, rejecting a suggestion or saying something is not true. Phrasings may be a flat refusal or a longer statement of disagreement. The scope covers responses that express denial or refusal. Such replies usually answer a yes or no question or an offer, and the user wants the assistant to treat it as a clear refusal.
  - training examples shown to the writer: _i don't believe that is possible, it is false; that would be a no; that would be "no_
  - verdict: 

- [ ] **yes**
  - short: The user answers affirmatively, confirming or agreeing with what was asked.
  - long: The user gives a positive reply to a question, agreeing or confirming something is true. Phrasings may be a simple affirmative or a longer statement of agreement. The scope covers responses that express confirmation. Such replies usually answer a yes or no question or an offer, and the user wants the assistant to treat it as clear agreement.
  - training examples shown to the writer: _it is true; i can confirm it is affirmative; the answer to that is a resounding yes_
  - verdict: 

- [ ] **change_accent**
  - short: The user asks the assistant to switch to a different speaking voice or accent.
  - long: The user wants the assistant to alter how it sounds when talking, for example by choosing a male voice or a regional accent. Requests may ask whether such a change is possible or tell the assistant to go ahead. The scope covers selecting the voice style and accent used for spoken replies.
  - training examples shown to the writer: _go ahead and switch to the male voice; can you use the male british accent; is there a way to change the voice to male_
  - verdict: 

- [ ] **change_speed**
  - short: The user asks the assistant to talk faster or slower than it currently does.
  - long: The user wants to adjust the pace of the assistant's speech, asking for a quicker or slower rate. Some requests mention voice settings in general. The scope covers changing how rapidly the assistant speaks its answers aloud. Such requests usually come from someone who finds the spoken answers hard to follow or too slow.
  - training examples shown to the writer: _please use a quicker rate of speech; could you slow down your speech; i need to change your voice settings_
  - verdict: 

- [ ] **credit_limit_change**
  - short: The user asks to raise the spending limit on one of their credit cards.
  - long: The user wants the credit ceiling on a card increased, sometimes naming a target amount. They may ask whether an increase is possible or how to obtain a larger limit from their issuer. The scope covers requests to change the allowed borrowing amount on an account.
  - training examples shown to the writer: _i'd like to increase my credit limit up to four thousand; is the limit on my visa card able to be increased; is there a way to get a larger limit on my bank of america card_
  - verdict: 

- [ ] **pin_change**
  - short: The user asks to set, change or retrieve the PIN for one of their cards.
  - long: The user wants to alter the personal identification number on a bank or credit card, sometimes giving the new digits and the account. Some ask to be told their current number. The scope covers managing card PIN codes. Such requests usually concern card security, whether choosing a fresh code or recovering one the user has forgotten.
  - training examples shown to the writer: _set my amex pin to 1234; i need my pin number; change my pin to 1234 on account ending with digits 4994_
  - verdict: 

- [ ] **distance**
  - short: The user asks how long a trip to a destination will take.
  - long: The user wants to know the travel time or distance involved in getting to a place, whether by driving, riding a bus or other means. Requests name a destination such as a restaurant, park or building. The scope covers estimating journey duration to a location.
  - training examples shown to the writer: _how long will it take to get to outback in phoenix; how long will it take me to drive to the park in west county; how long will a bus ride take if i'm going to the capitol building_
  - verdict: 

- [ ] **what_is_your_name**
  - short: The user asks what the assistant is called.
  - long: The user wants to know the name of the assistant or what it prefers to be addressed by. Phrasings ask for its name. The scope covers questions about the assistant's own name. Such questions usually come from a user who is getting acquainted with the assistant and expects a simple, direct answer.
  - training examples shown to the writer: _what name do you want to be called; what would you like to be called; do you have a name i should call you by_
  - verdict: 

- [ ] **user_name**
  - short: The user asks what name the assistant uses for them.
  - long: The user wants to know whether the assistant knows their name and what it calls them. Phrasings ask what they are referred to as. The scope covers questions about how the assistant addresses the user. Such questions usually come from a user testing whether the assistant remembers who they are and how it addresses them.
  - training examples shown to the writer: _call me by my name; what do you think you will refer to me as; do you call me a certain name_
  - verdict: 

- [ ] **change_user_name**
  - short: The user tells the assistant what name or title it should use when addressing them.
  - long: The user wants the assistant to refer to them by a particular name, nickname or title. Phrasings include stating their name outright or asking to be called something specific. The scope covers setting or updating the name by which the assistant addresses the user.
  - training examples shown to the writer: _i want you to call me lord; i am josh; just call me sam_
  - verdict: 

- [ ] **change_ai_name**
  - short: The user asks to give the assistant a new name or nickname.
  - long: The user wants to rename the assistant, choosing a name they would rather call it by. Phrasings ask for permission to use a particular name or simply tell the assistant that its name is now something else. The scope covers setting the name by which the assistant itself is addressed.
  - training examples shown to the writer: _can i call you dave; change your name to ginger; can i change your name to buttercup_
  - verdict: 

## banking77 (77 intents)

### A. Random 10% sample (8)

- [ ] **card_arrival**
  - short: The user has been waiting for a card to be delivered and it has not turned up.
  - long: The user ordered a card and it has not reached them. They may say it seems to have gone missing, ask how to follow its delivery, or simply report that they are still waiting. The scope covers worries about a card that was sent but has not been received, and tracking its progress.
  - training examples shown to the writer: _I'm still waiting for my card.; How can I periodically check the delivery of the card you sent?; My card appears to have never arrived?_
  - verdict: 

- [ ] **declined_card_payment**
  - short: The user asks why a payment made with their card was refused or did not go through.
  - long: The user tried to pay for something with their card, for example in a shop or online, and the payment failed. They are unsure of the reason and want to understand it and solve it. The scope covers explanations for rejected purchases made with the card.
  - training examples shown to the writer: _Why did my card payment not work?; I'm not sure why the card payment didn't work.; I could not get my card to work at a shop._
  - verdict: 

- [ ] **lost_or_stolen_card**
  - short: The user has lost their card or had it stolen and needs to know what to do.
  - long: The user cannot find their card or believes someone took it, and wants to secure the account. They may ask for the next steps, or for help finding where the card was last used. The scope covers reporting a missing physical card and dealing with the consequences.
  - training examples shown to the writer: _I have lost my card! What is my next step?; I misplaced my card and I dont know where the last place is where I used the card last. Can you look at my account and tell me the last place I used the card?; My card was stolen_
  - verdict: 

- [ ] **pending_cash_withdrawal**
  - short: The user has a cash withdrawal that is still pending and wants to know what is happening.
  - long: The user tried to take money out at a machine, and the transaction shows as pending, sometimes even though no cash was dispensed. They ask whether they will still be charged and whether it can be cancelled. The scope covers withdrawals and machine transactions that remain unsettled.
  - training examples shown to the writer: _Hi there, earlier today I tried to take money out of an ATM machine, and something wasn't working.  I didn't actually receive the money, but I just checked and it says that the transaction is still pending.  Can you tell me what's going on here? Am I still being charged for the withdrawal even though I didn't end up getting any money?; My last ATM request did not go through due to a declined card. Please cancel the request on my account.; How is my ATM deposit not available yet?_
  - verdict: 

- [ ] **request_refund**
  - short: The user wants their money back for a purchase or wants a transaction reversed.
  - long: The user asks to be given a refund for something they bought, or wants a charge on their account undone. They may be in a hurry and want to cancel a payment made for an item. The scope covers requests to reclaim money or reverse a transaction.
  - training examples shown to the writer: _How do I reverse a transaction on my account?; Can I get a refund?; I need a refund and cancel a transaction on an item I purchased and i need it as soon as possible, please!_
  - verdict: 

- [ ] **reverted_card_payment?**
  - short: The user sees that a card payment they made was cancelled and the money came back to them.
  - long: The user is surprised that a purchase paid by card has been undone and the funds returned to their account, sometimes after they already received the goods. They want an explanation of why the payment was cancelled. The scope covers card payments that were reversed unexpectedly.
  - training examples shown to the writer: _I an not sure but it looks as if a card payment I made was cancelled.; There's a problem - I bought something about a week or two ago but just today the payment somehow came back into my account! I already received the item though, what's going on here?; Around one or two weeks ago I purchased something but there's seems to be an issue. I have already received one of the items, but today the money was placed back into my account. What is happening?_
  - verdict: 

- [ ] **topping_up_by_card**
  - short: The user used a card to add money but the funds are not visible, or asks how to do it.
  - long: The user tried to add money to their account with a credit or debit card and cannot see it in their balance, or reports it as gone. They may also ask about the steps needed to move money in with a card. The scope covers card-funded deposits and their results.
  - training examples shown to the writer: _I can't see my top up in my wallet!; I used my card to top-up but the money is gone!; What do I need to do to transfer money with my credit card?_
  - verdict: 

- [ ] **transfer_timing**
  - short: The user asks how long a transfer will take to be processed and arrive.
  - long: The user is waiting for a transfer, possibly an urgent or international one, and wants to know how much longer it will take or when it will show up in the account. The scope covers questions about the time needed for transfers to be completed or posted.
  - training examples shown to the writer: _It's been a couple days how much longer do I have to wait for my transfer?; There is an urgent transfer I need to make from China.  How long will it take to get it processed?; When will my transfer post to my account?_
  - verdict: 

### B. Flagged by the writer (7 not already in A)

- [ ] **verify_source_of_funds**
  - short: The user wants to check where money in their account came from or who sent it.
  - long: The user wants to look at the origin of funds that appeared in their account and see who the sender was. They may also ask how to check their balance. The scope covers finding information about the source and details of incoming money.
  - training examples shown to the writer: _Can I check to see where the funds came from?; Is there a way for me to check my balance?; where can I see who sent me funds_
  - verdict: 

- [ ] **top_up_by_cash_or_cheque**
  - short: The user asks how they can add money to their account using cash, cheques or other available methods.
  - long: The user wants to know which ways exist to fund their account, such as paying in physical cash, cheques, online, or through other apps. They ask how to proceed with a specific method. The scope covers general questions on available channels for adding funds.
  - training examples shown to the writer: _What apps can I use to top up my account?; Can I top up online?; How do I use cash to top up my account?_
  - verdict: 

- [ ] **get_physical_card**
  - short: The user asks how they will receive the PIN and other details for a physical card.
  - long: The user is expecting a physical card and wonders about the associated PIN, for example whether it arrives together with the card or how it is delivered, particularly if they have not been given one yet. The scope covers questions about obtaining the card and its secret code.
  - training examples shown to the writer: _I'm not sure what to do about the PIN, because I don't have one yet.; Will my pin number be sent with my card?; How is my PIN sent?_
  - verdict: 

- [ ] **card_linking**
  - short: The user wants to connect an existing or found card to their app or account so it works again.
  - long: The user has a card that does not appear in the app or that they previously reported as lost and have since found. They want to link it to their account or reactivate it for use. The scope covers attaching a card to the account and bringing back a card that was earlier disabled.
  - training examples shown to the writer: _Is it possible to reactivate the card I thought I lost but found this morning in my jacket?; how do I get my card to show in the app?; Can I reactivate my card? I reported it lost and found it this morning in my jacket._
  - verdict: 

- [ ] **contactless_not_working**
  - short: The user says tap-to-pay on their card has stopped working and wants help fixing it.
  - long: The user finds that the contactless feature of their card fails when they try to pay by tapping at terminals. It may have stopped suddenly and not work anywhere. They ask how to troubleshoot it or whether a new card is needed. The scope covers problems with near-field tap payments.
  - training examples shown to the writer: _How can i get new card?; I'm confused. My contactless is suddenly not working anywhere that I try to use it. How do I fix it?; How do I troubleshoot when contactless doesn't work?_
  - verdict: 

- [ ] **verify_top_up**
  - short: The user asks how to verify a top up and where to find the verification code on the card.
  - long: The user is trying to confirm a card used to add money and wants to know where the verification number is located. They ask how to complete the verification step for the card they use for funding. The scope covers questions about confirming or validating a funding card.
  - training examples shown to the writer: _Where is the top-up verification code?; Is the verification number on the top up card; Please tell me how to verify my top up card._
  - verdict: 

- [ ] **why_verify_identity**
  - short: The user questions the need for identity verification and asks about alternatives or speeding it up.
  - long: The user is hesitant about proving who they are and asks why it is needed. They may not want to use the offered method, ask whether the account can be used before the check is finished, or want to make the process quicker. The scope covers reasons and conditions of identity verification.
  - training examples shown to the writer: _I don't want to use this method to identify myself.; Can I go ahead and use my account even though my identify hasn't been verified yet?; how do I speed up identity verification?_
  - verdict: 

## hwu64 (64 intents)

### A. Random 10% sample (7)

- [ ] **audio_volume_up**
  - short: The user asks the assistant to make the sound louder by raising the playback volume.
  - long: The user has trouble hearing the audio and wants the level increased. Typical requests ask to turn it up, boost the media volume, or make the current music easier to hear. The scope covers any request to raise the output level of speakers or media playing on the device, by a small or large amount.
  - training examples shown to the writer: _can you turn it up a little; i need to hear the volume of the current music; turn up media volume_
  - verdict: 

- [ ] **datetime_query**
  - short: The user asks the assistant for the current date or time, or when a particular day falls.
  - long: The user wants basic calendar or clock information. Typical requests ask what today's date is, what the time or date is in some city, or on which day a holiday or event occurs. The scope covers factual questions about dates, days, and the present time, without involving the user's personal schedule.
  - training examples shown to the writer: _what day is easter; date in new york; just let me know the current date today_
  - verdict: 

- [ ] **email_querycontact**
  - short: The user asks the assistant to look up details about a person stored in their contacts.
  - long: The user wants to retrieve information from their address book. Typical requests ask for a named person's phone number or email address, or ask which contact appears most often in call records. The scope covers finding and reporting saved contact details and simple facts about the people the user knows.
  - training examples shown to the writer: _what's john's home phone number; can you please give me john's email; who is the most frequently called person in my phone book_
  - verdict: 

- [ ] **iot_wemo_off**
  - short: The user asks the assistant to turn off a smart plug or socket.
  - long: The user wants power cut to an appliance connected through a smart outlet. Typical requests tell the assistant to switch off or disable the plug or socket, sometimes with typos or shorthand. The scope covers deactivating networked power outlets and whatever device is attached to them.
  - training examples shown to the writer: _off the plug; disable smart socket; disable my okug_
  - verdict: 

- [ ] **play_game**
  - short: The user asks the assistant to start or find a game to play.
  - long: The user wants to play a game through the assistant or device. Typical requests name a particular video game to launch or locate, or suggest a simple game such as rolling dice. The scope covers opening, finding, and starting games and playful activities.
  - training examples shown to the writer: _start up bejeweled; can you find animal crossing; let's roll the dice_
  - verdict: 

- [ ] **qa_definition**
  - short: The user asks the assistant for the meaning or dictionary definition of a word.
  - long: The user wants to learn what a word or term means. Typical requests ask the assistant to look up a definition, to cite how a specific dictionary defines a word, or simply to say what an everyday object is. The scope covers explanations of words and concepts.
  - training examples shown to the writer: _how does merriam webster define ultra; look up the definition to ambulance; what is laptop_
  - verdict: 

- [ ] **transport_ticket**
  - short: The user asks the assistant to book or purchase a travel ticket.
  - long: The user wants to reserve transport for a trip. Typical requests ask the assistant to get or make a train ticket, or to book a journey to a destination. The scope covers buying and reserving tickets for trains and similar public transport.
  - training examples shown to the writer: _get train ticket; could you make a train ticket for me; book me a train ride covering five destinations to see in new york_
  - verdict: 

### B. Flagged by the writer (7 not already in A)

- [ ] **general_quirky**
  - short: The user makes an unusual, open-ended, or personal query about the assistant or what they could do.
  - long: The user asks something offbeat that does not fit a standard task category. Typical utterances question whether the assistant is a person, ask vague things about what the user is doing today, or ask what features are available for a topic such as fitness. The scope covers miscellaneous chit-chat and curiosity about the assistant's nature or abilities.
  - training examples shown to the writer: _are you human; what am i doing today; show me what i can do with fitness_
  - verdict: 

- [ ] **iot_hue_lighton**
  - short: The user asks the assistant to switch on the smart lights in a particular place.
  - long: The user wants illumination turned on. Typical requests name a spot such as a balcony or a corner and ask for its lights to come on, and some use loosely worded phrasing for turning lights on or off. The scope covers powering up connected lamps and bulbs in a chosen area.
  - training examples shown to the writer: _turn corner light on; please turn on my balcony lights; lights out_
  - verdict: 

- [ ] **audio_volume_mute**
  - short: The user asks the assistant to silence the sound output completely or pause audio for a while.
  - long: The user wants the device to go quiet right away. Typical requests ask to mute the speakers, bring the volume down to nothing, or stop the sound for a short time. The scope covers fully silencing audio output and general volume control requests that lean toward making everything quiet.
  - training examples shown to the writer: _set volume to zero; please stop for a bit; volume control_
  - verdict: 

- [ ] **music_likeness**
  - short: The user tells the assistant about their musical tastes or rates music they like.
  - long: The user shares preferences about songs, artists, or genres so the assistant can learn what they enjoy. Typical utterances name a favorite singer or an all-time favorite track, or give a numeric rating to the music currently playing. The scope covers expressing likes and giving feedback on music.
  - training examples shown to the writer: _my all time favorite song is something like this from chainsmokers; my favorite singer is shakira; rate five_
  - verdict: 

- [ ] **social_post**
  - short: The user asks the assistant to publish a message or complaint on a social media platform.
  - long: The user wants to post content to a social network on their behalf. Typical requests ask to tweet a complaint to a company about a delayed order or a faulty product, or to submit a grievance. The scope covers composing and publishing posts, messages, and public complaints to social accounts.
  - training examples shown to the writer: _tweet a complaint to amazon about late shipment; i need to submit a complaint; tweet a complaint to apple about my iphone seven_
  - verdict: 

- [ ] **cooking_recipe**
  - short: The user asks the assistant for cooking instructions, recipes, or food measurement information.
  - long: The user wants help with preparing food in the kitchen. Typical requests ask how to make a particular dish, how to cook something in general, or how to convert between cooking quantities such as spoons and cups. The scope covers recipes, ingredient amounts, and practical culinary guidance.
  - training examples shown to the writer: _use google to show me how to cook; how to make cheesecake; how many teaspoons are in a cup_
  - verdict: 

- [ ] **iot_hue_lightup**
  - short: The user asks the assistant to make the smart lights brighter by raising their level.
  - long: The user finds the room too dark and wants more light output. Typical requests ask for the lights to be a little brighter, to be turned up in a specific room, or to open the lighting controls. The scope covers increasing the brightness of connected lights that are already in use.
  - training examples shown to the writer: _pull up lights control; a little brighter thanks; turn up the lights in the living room_
  - verdict: 

## massive_en (60 intents)

### A. Random 10% sample (6)

- [ ] **datetime_query**
  - short: The user asks the assistant for the current time, date or day of the week.
  - long: The user wants to know a time or calendar fact. Typical requests ask what time it is now, here or in a named city, or what weekday a certain date falls on. The scope covers asking for the present time, date information and simple calendar lookups, without any conversion between zones.
  - training examples shown to the writer: _time please; is the twenty second a tuesday; what time is it in boston_
  - verdict: 

- [ ] **iot_hue_lightchange**
  - short: The user asks the assistant to change the color of their smart lights.
  - long: The user wants the hue of the connected lighting altered. Typical requests name a color to switch to, such as blue or white, or express dislike of the current colors and ask for something different. The scope covers changing the color or tone of smart bulbs in a room or throughout the home.
  - training examples shown to the writer: _make the lights blue in here; i do not like these colors in the house; white_
  - verdict: 

- [ ] **lists_createoradd**
  - short: The user asks the assistant to start a new list or add an item to one.
  - long: The user wants to record something in a list. Typical requests ask the assistant to make a new list with a given title, or to put an item, task or appointment onto an existing list such as a to-do or shopping list. The scope covers creating lists and appending entries to them.
  - training examples shown to the writer: _add appointment in the list; i want to make a list and this should be automatically saved as a text file with the title list; add the item to a list_
  - verdict: 

- [ ] **qa_maths**
  - short: The user asks the assistant to calculate or answer a mathematical question.
  - long: The user wants a numeric or mathematical result. Typical requests ask for a percentage of a number, a simple arithmetic or algebra answer, or whether one number divides evenly into another. The scope covers calculations, equations and basic math questions spoken aloud.
  - training examples shown to the writer: _is one divisible by three; what is by plus y.; what is twenty percent of one hundred and fifty_
  - verdict: 

- [ ] **qa_stock**
  - short: The user asks the assistant about the price or performance of a company's shares.
  - long: The user wants financial market information about a company. Typical requests ask what a company's stock is worth right now, how its share price has changed, or how a particular ticker is performing. The scope covers looking up stock prices and movements.
  - training examples shown to the writer: _what's the change in best buy stick; less stock price; what is starbuck's stock worth_
  - verdict: 

- [ ] **takeaway_order**
  - short: The user asks the assistant to order food from a restaurant for delivery or pickup.
  - long: The user wants a meal purchased from a food outlet. Typical requests name a dish or restaurant chain, such as a pizza place or burrito shop, and ask the assistant to place an order. The scope covers placing takeaway and delivery food orders.
  - training examples shown to the writer: _i would like to have a sushi can you order me a lunch; put an order in for two pizzas from dominoes; order me some chipotle_
  - verdict: 

### B. Flagged by the writer (6 not already in A)

- [ ] **audio_volume_other**
  - short: The user makes a general request about adjusting or changing the sound level without giving a direction.
  - long: The user wants to deal with the volume but does not say whether it should go louder or quieter. Typical requests ask to open the volume controls, adjust the sound, or set it to a certain level or percentage. The scope covers vague or non-directional volume adjustments, such as setting an exact level or showing the settings.
  - training examples shown to the writer: _adjust sound; volume settings please; adjust the volume_
  - verdict: 

- [ ] **general_quirky**
  - short: The user makes an unusual, open-ended or offbeat request that has no clear practical task.
  - long: The user says something odd, speculative or hard to categorize. Typical utterances are random phrases, hypothetical questions about the future, or loose requests for suggestions that need opinion or imagination. The scope covers miscellaneous chatty or whimsical prompts that do not match a standard task.
  - training examples shown to the writer: _decentralized design; what would africa look like in ten years; what would be a good romantic dinner_
  - verdict: 

- [ ] **play_audiobook**
  - short: The user asks the assistant to play, pause or resume an audiobook.
  - long: The user wants to listen to a book read aloud. Typical requests ask the assistant to continue a title from where they stopped, begin a named book, or delay the start of playback for a few minutes. The scope covers starting and controlling audiobook playback.
  - training examples shown to the writer: _i need a break start it after five minutes; play a rock; i want to start war and peace where i left off_
  - verdict: 

- [ ] **iot_wemo_on**
  - short: The user asks the assistant to turn on a smart plug or connected socket.
  - long: The user wants power supplied to a device connected through a smart plug. Typical requests refer to a Wemo socket or smart outlet and ask for it to be activated, sometimes to power a particular appliance or gadget such as a water heater. The scope covers switching smart plugs on.
  - training examples shown to the writer: _please turn on wemo socket; turn on the wemo plug socket to plug in my dongle; turn on the geyser_
  - verdict: 

- [ ] **music_likeness**
  - short: The user tells the assistant that they like the song that is playing.
  - long: The user expresses positive feelings about the current music. Typical utterances praise the track as relaxing or beautiful, say they enjoy it, or ask the assistant to give it a good rating or save the opinion. The scope covers giving positive feedback or ratings about songs.
  - training examples shown to the writer: _add opinion; the music of this song is very melodious and relaxing; please rate this song five stars please_
  - verdict: 

- [ ] **transport_query**
  - short: The user asks the assistant about public transport times, bookings or remaining travel time.
  - long: The user wants information about a journey. Typical requests ask when a train arrives at a station, ask to reserve a seat, or ask how much time is left before reaching a destination. The scope covers schedules, arrival times and trip details for public and general transport.
  - training examples shown to the writer: _what time does virgin train arrive at manchester; can you reserve a ticket to grand rapids by train; at four p. m. how long will be the remaining travel time to the destination_
  - verdict: 
