# Error review: browser model (ONNX q8) on DailyDialog test

1648 of 7740 utterances are misclassified (21.3%). The tables below show the 8 most frequent confusions with up to 8 random examples each (seed 0). Context is the two previous turns, separated by `</s>`.

## Most frequent confusions

| Gold | Predicted | Count | Share of gold class |
|---|---|---:|---:|
| neutral | joy | 671 | 11% |
| joy | neutral | 227 | 22% |
| neutral | surprise | 208 | 3% |
| neutral | sadness | 146 | 2% |
| neutral | anger | 64 | 1% |
| joy | surprise | 55 | 5% |
| neutral | disgust | 53 | 1% |
| anger | neutral | 46 | 39% |
| sadness | neutral | 43 | 42% |
| neutral | fear | 23 | 0% |
| anger | surprise | 19 | 16% |
| disgust | neutral | 17 | 36% |
| surprise | neutral | 15 | 13% |
| surprise | joy | 10 | 9% |
| sadness | anger | 7 | 7% |

301 errors are made with 90% confidence or more.

## Gold neutral, predicted joy (671)

| Context | Utterance | Confidence |
|---|---|---:|
| – | Every time when heroes came back from the battlefield , we took our hats off to them . | 0.58 |
| With pleasure . </s> I appreciate the building so much . I am wondering if you could take a picture of me against the building . | No problem . | 0.91 |
| Can I have the roll of film developed here ? | Surely of course . | 0.57 |
| Was it expensive ? </s> No , it wasn't expensive . It was on sale for 20 dollars . | That's cheap . | 0.54 |
| Yes , that would be best . Now , for food should we have Chinese or American food ? </s> American food would be the best choice . | That would be great . What kind of music would you like , a band or recorded music ? | 0.82 |
| Yes , of course . I am Monica . I have made an appointment with your HR manager . </s> Just a minute please . I ’ ll make a call to the HR office . Yes , they … | Thank you very much . | 0.81 |
| – | Nicole , your Fettucini is very ... unique . | 0.60 |
| what should I bring with me ? </s> we've got plenty of inflatables , but if you want to sit on a chair , you'll have to bring your own sunlounger . | I can just use my beach towel . I love lazing around in the sun . | 0.62 |

## Gold joy, predicted neutral (227)

| Context | Utterance | Confidence |
|---|---|---:|
| What are you going to do next year ? | I want to go traveling . | 0.94 |
| This dish taste terrific . Would you like to try a little ? It is a little hot , but very good . </s> I like hot food , especially Sichuan cuisine . | Would you like another beer ? | 0.60 |
| Oh , do you go hiking often ? </s> I go as much as I can . I love hiking because you can really get in touch with nature . | It would be nice to get out of the city . Do you want some company ? | 0.66 |
| Can you ride a horse ? </s> Yes , I can . I don ’ t ride regularly though . How about you ? | I can ride too . Perhaps we could go horse riding together at the weekend ? | 0.55 |
| – | Ms Anderson , my name is Mike . I am Division Chief of ABC Company . Welcome to Toronto . | 0.81 |
| Are you interested in history ? | Yes , I am . I enjoyed studying it at school , though I had trouble remembering all the dates , so my teacher never gave me good marks . | 0.83 |
| Well , I'd like to , but I am not sure I have time . </s> Oh , come on ! Just a quick one ! | All right , just a quick one . | 0.75 |
| Good morning , sir . Sorry to disturb you . May I make up the room now ? </s> Yes , please . We're on our way out , so we put the ' make up ' sign on . Could y… | No problem , sir . Everything will be ready when you come back . | 0.68 |

## Gold neutral, predicted surprise (208)

| Context | Utterance | Confidence |
|---|---|---:|
| They're 250NT each , but they're not edible . They're only used for worship . </s> Hmm , 250NT is ... 8 dollars ? ! ! And you can't even eat them ? You're craz… | Wait ! Don't go just yet . These bananas are pretty cheap--only 35NT for this bunch . | 0.74 |
| Yeah , she's hot . Radiator's leaking . Looks like you were running her pretty hard . </s> That must have been just before I got the speeding ticket . | Did you have an accident recently ... Hey , wait a second ! I know this car ! | 0.44 |
| guess what ? I've got great news ! | what is it ? | 0.46 |
| Anything wrong with it ? </s> Yes . When I spread it out back home , I found this hole . | Oh , how awful ! May I have a look at the invoice ? | 0.71 |
| Fine , thank you . I haven ’ t seen you for quite some time . What have you been up to recently ? </s> I have been spending a lot of time watching movies at ho… | Oh , how can you be infatuated with horror films ? They're so scary . | 0.67 |
| – | Excuse me , I would like to know something about this campus . Right now it seems very big and confusing ! I have no idea where I am going or what I am doing . | 0.50 |
| Hug ! And this sweater from my aunt ? Isn ’ t it hideous ? </s> I guess . | Are you even listening ? I ’ m trying to have a conversation with you . | 0.87 |
| How about eating out for a drink with me tonight . | Tonight ? I'm afraid I can't . I've promised Mark to go to the gym . Can we make it tomorrow ? | 0.86 |

## Gold neutral, predicted sadness (146)

| Context | Utterance | Confidence |
|---|---|---:|
| It's a long story . In a word , I didn't do a good job of it . I messed up a business deal , a deal that would have made ten million dollars and I messed it up… | I am trying to find a job asap . Lily doesn't know yet . I didn't tell her . I spent the past three days at the coffee shop next to your office , and she thoug… | 0.53 |
| If you pass the interview , the personnel department will inform you within two weeks . </s> But if I don't pass , will you call me ? | I'm sorry we won't . You can wait for two weeks . If you don't get a telephone call , it means that you weren't successful . | 0.93 |
| Mr.James . I know that office hour is up now , but could you work during the weekend and finish the translations ? </s> Well , unfortunately I have got somethi… | Oh , I'm sorry.However , if you could help me out , I'll double the pay for the hours worked . | 0.71 |
| i wish i could , but it's my mums birthday . </s> Maybe next week . | Much as I ' d like to , I am afraid i wont be free next week , I have a lot of work . | 0.80 |
| I ’ m afraid I spoke in all of the table clock . </s> Never mind about that . | I ’ m terribly sorry , Won ’ t you let me pay for ? | 0.85 |
| That is 413-447-9662 ? </s> No , that's 447-9626 . | Oh , I'm sorry , 447-9626 . | 0.96 |
| Thank you , Mr.Burton.Can you please hold for a moment ? I'll check to see if she is available . </s> No problem . | I'm sorry , Ms.Jenkins is away from her desk.She has already left for lunch.Would you like to leave a message for her ? | 0.70 |
| May I know where you are going ? </s> Yes . I want to go to Beijing Hotel . | I'm sorry . You are going in the wrong direction . | 0.89 |

## Gold neutral, predicted anger (64)

| Context | Utterance | Confidence |
|---|---|---:|
| Hey Sandra , what's wrong ? You look furious ! </s> I've had it with Tim ! I think I'm going to quit ! | But Sandra ... you love your job ! You spent months trying to get this position . It's perfect for you ! | 0.37 |
| Of course it does ! They tell you general and obvious things like that you will be successful or have a big house . I think most of the times they are just sca… | All superstitious nonsense ! I would still like to go to one and see what he or she has to say , just for kicks . | 0.37 |
| – | Bother the flies ! | 0.58 |
| Let me explain . I didn't mean to hurt you ... </s> How dare you ! ( starts to walk off ) | Hang on one second . Hear me out , just this once , Isabella ! | 0.57 |
| I'm too tired now . I've already worked for 12 hours overtime ! </s> God ! Don't you think they should get you an assistant ? | Yes , they were supposed to , but so far nobody's turned up , and I have to do the work alone . This is the first break I've had all day . | 0.39 |
| Well , the nurse game me plenty of painkillers , but it did feel uncomfortable . I wasn ’ t permitted to eat anything for 48 hours . That was the worse thing .… | I certainly was ! However , the doctor gave me a list of food I couldn ’ t eat for another 72 hours , and steak was on the list ! | 0.38 |
| How about you and Tom ? What time is your wedding ? </s> Don ’ t be kidding , OK ? | What ’ s the matter ? So angry . I ’ m just playing a joke with you . | 0.42 |
| And ? </s> And she did her best to pull out the thorn in her flesh and the boy lost whatever made him happy . | Poor child ! | 0.19 |

## Gold joy, predicted surprise (55)

| Context | Utterance | Confidence |
|---|---|---:|
| Diane Grant ? I haven't seen you for ages ! | Brian ! How have you been ? | 0.95 |
| Of course ! And here's the best part , they are court side seats ! </s> How in the world ! Who came up with seats like that from your company ? | Some guy in the accounting department has a brother on the team ! | 0.45 |
| Steve ! Haven't seen you in ages ! How long's it been ? </s> It's got to be almost a year now . | How have you been ? | 0.59 |
| What did he say ? </s> He said he would tell us the secret of becoming a successful man . | It ’ s too good to be true ! If I were there , I would ask him if he himself was a successful man . | 0.67 |
| Have you seen this news article ? Apparently an organization has made a list to name the new seven wonders of the world and people could vote for them online . | Wow , that's really interesting . So who won ? | 0.90 |
| It's more than special . You can find as many kinds of animals as you can put a name to and more . </s> Oh , really ? are there any snakes ? | Snakes ? there are even rodents and monkeys ! it's a world of exotic pets . | 0.90 |
| Two , I hope and I hope that by telling me about them you are planning on taking me ! </s> Of course ! And here's the best part , they are court side seats ! | How in the world ! Who came up with seats like that from your company ? | 0.93 |
| It's exciting news ! If we find a second solar system , we might find a second earth ! </s> You mean with people on it ? | Yes ! Isn't that exciting ? | 0.77 |

## Gold neutral, predicted disgust (53)

| Context | Utterance | Confidence |
|---|---|---:|
| Mary said that she was really pleased with the photography . </s> I found it very disappointing . | She liked the acting , too , because that's what she wanted to see . | 0.85 |
| To tell you the truth , I don't like it . It's too noisy . </s> And the tango ? | Oh , it's really beautiful , but I just can't do it well . | 0.53 |
| Aunt Rose ! That mole is so huge ! OK , my turn . He has a crooked nose and full lips . He has quite a few freckles and an oval face . Oh , he is also bald ! <… | Not funny . | 0.37 |
| What did you watch ? </s> I saw the Sixth Sense . I didn't know it was going to be so scary . | I remember that . It was a great movie . But it was definitely scary . | 0.48 |
| Yesterday I had a quarrel with my roommate . I'm really fed up with all this . | Tell me what seems to be the problem . | 0.65 |
| Steven , shall we go shopping tomorrow ? | Hum ... Why not go shopping the day after tomorrow ? Tomorrow is Saturday . I hate all the hustle and bustle of Saturday shopping . | 0.83 |
| It's hard to say , but I do love the foxtrot and waltz . </s> How about rock'n'roll ? | To tell you the truth , I don't like it . It's too noisy . | 0.73 |
| – | It's too hot to read . | 0.78 |

## Gold anger, predicted neutral (46)

| Context | Utterance | Confidence |
|---|---|---:|
| Are you even listening ? I ’ m trying to have a conversation with you . </s> And I ’ m trying to watch the game , but you ’ re yapping on about your new clothe… | Well I have to decide which gifts to keep and which to exchange for better ones when I go to the Boxing Day sales this afternoon ! | 0.47 |
| Oh , Jim . I told you . No pets . It'll make a mess of this house . </s> Please , Mummy . Everybody else in my class keeps a pet . Please , I'll take care of i… | No way . It might belong to somebody else . You can't keep it here . | 0.76 |
| – | Is that pesky lady coming to the office again ? | 0.95 |
| – | What ’ s the problem ? Things are getting out of hand . You keep sticking your nose where it doesn ’ t belong . | 0.42 |
| Says who ? I don't think that is necessarily the case . </s> You know , now that I think about it , I really don't have much more to say to you at all ! | Whatever you say ! | 0.36 |
| – | Why don't you watch where you're going ? | 0.94 |
| Is that pesky lady coming to the office again ? </s> Yeah , I'm afraid so . | If there's one thing that bugs me , it's her critical attitude . | 0.47 |
| Well , he did it anyway . Then he came into my room and shot all his shit blah blah blah ... you know . </s> What did you do ? | I shouted it back of course . | 0.85 |
